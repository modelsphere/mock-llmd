package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestMockServer_TokenLiteral_NonStreaming(t *testing.T) {
	reqBody := `{"model":"test-model","stream":false,"messages":[{"role":"user","content":"hello"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("X-Mock-Output-Tokens", "3")
	req.Header.Set("X-Mock-Token-Literal", "custom_word")
	req.Header.Set("X-Mock-TTFT-Ms", "0")
	req.Header.Set("X-Mock-Chunk-Interval-Ms", "0")

	rr := httptest.NewRecorder()
	handleChatCompletions(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", rr.Code)
	}

	var resp map[string]any
	if err := json.NewDecoder(rr.Body).Decode(&resp); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}

	choices, ok := resp["choices"].([]any)
	if !ok || len(choices) == 0 {
		t.Fatalf("missing choices")
	}
	choice := choices[0].(map[string]any)
	message := choice["message"].(map[string]any)
	content := message["content"].(string)

	expectedSuffix := "custom_word custom_word custom_word"
	if !strings.HasSuffix(content, expectedSuffix) {
		t.Errorf("expected content to end with %q, got %q", expectedSuffix, content)
	}
}

func TestMockServer_TokenLiteral_Streaming(t *testing.T) {
	customWord := "hello_stream"
	reqBody := ChatCompletionRequest{
		Model:  "test-model",
		Stream: true,
		Mock: &MockOverrides{
			OutputTokens:      ptrInt(4),
			TokenLiteral:      &customWord,
			TTFTMs:            ptrInt(0),
			ChunkIntervalMs:   ptrInt(0),
			TokensPerChunkMin: ptrInt(1),
			TokensPerChunkMax: ptrInt(1),
		},
	}
	bodyBytes, _ := json.Marshal(reqBody)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(bodyBytes))

	rr := httptest.NewRecorder()
	handleChatCompletions(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", rr.Code)
	}

	out, _ := io.ReadAll(rr.Body)
	outStr := string(out)

	if !strings.Contains(outStr, `"content":"hello_stream"`) {
		t.Errorf("expected output to contain custom token literal, got:\n%s", outStr)
	}
	if strings.Contains(outStr, `"content":"token"`) {
		t.Errorf("unexpected default 'token' found in output when overridden:\n%s", outStr)
	}
}

func ptrInt(v int) *int {
	return &v
}

func TestResponses_NonStreaming_StringAndArrayInput(t *testing.T) {
	cases := []struct {
		name  string
		input string
	}{
		{name: "string", input: `"hello world"`},
		{name: "item_array_string_content", input: `[{"role":"user","content":"hello from item"}]`},
		{name: "item_array_parts", input: `[{"role":"user","content":[{"type":"input_text","text":"hello part"}]}]`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"model":"test-model","stream":false,"input":` + tc.input +
				`,"max_output_tokens":4,"mock":{"ttft_ms":0,"chunk_interval_ms":0,"cache_tokens":1,"token_literal":"ok"}}`
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			rr := httptest.NewRecorder()
			handleResponses(rr, req)

			if rr.Code != http.StatusOK {
				t.Fatalf("expected 200 OK, got %d: %s", rr.Code, rr.Body.String())
			}
			raw := rr.Body.String()
			usageIdx := strings.Index(raw, `"usage":`)
			outputIdx := strings.Index(raw, `"output":`)
			if usageIdx < 0 || outputIdx < 0 || usageIdx >= outputIdx {
				t.Fatalf("expected usage before output in JSON, got: %s", raw)
			}

			var resp responsesObject
			if err := json.Unmarshal([]byte(raw), &resp); err != nil {
				t.Fatalf("decode response: %v", err)
			}
			if resp.Object != "response" || resp.Status != "completed" {
				t.Fatalf("unexpected object/status: %+v", resp)
			}
			if resp.Usage == nil || resp.Usage.OutputTokens != 4 {
				t.Fatalf("expected output_tokens=4 from max_output_tokens, got %+v", resp.Usage)
			}
			if resp.Usage.InputTokensDetails.CachedTokens != 1 {
				t.Fatalf("expected cached_tokens=1, got %+v", resp.Usage)
			}
			if resp.Usage.TotalTokens != resp.Usage.InputTokens+resp.Usage.OutputTokens {
				t.Fatalf("total_tokens mismatch: %+v", resp.Usage)
			}
			if len(resp.Output) != 1 || resp.Output[0].Type != "message" || len(resp.Output[0].Content) != 1 {
				t.Fatalf("unexpected output: %+v", resp.Output)
			}
			if !strings.HasSuffix(resp.Output[0].Content[0].Text, "ok ok ok ok") {
				t.Fatalf("unexpected message text: %q", resp.Output[0].Content[0].Text)
			}
		})
	}
}

type sseEvent struct {
	event string
	data  string
}

func parseSSEEvents(t *testing.T, raw string) []sseEvent {
	t.Helper()
	var events []sseEvent
	var cur sseEvent
	for line := range strings.SplitSeq(raw, "\n") {
		line = strings.TrimRight(line, "\r")
		if line == "" {
			if cur.event != "" || cur.data != "" {
				events = append(events, cur)
				cur = sseEvent{}
			}
			continue
		}
		if after, ok := strings.CutPrefix(line, "event: "); ok {
			cur.event = after
		} else if after, ok := strings.CutPrefix(line, "data: "); ok {
			cur.data = after
		}
	}
	if cur.event != "" || cur.data != "" {
		events = append(events, cur)
	}
	return events
}

func TestResponses_Streaming_EventOrderAndUsageBeforeOutput(t *testing.T) {
	body := `{"model":"test-model","stream":true,"input":"hi","max_output_tokens":3,` +
		`"mock":{"ttft_ms":0,"chunk_interval_ms":0,"tokens_per_chunk_min":1,"tokens_per_chunk_max":1,"token_literal":"tok"}}`
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
	rr := httptest.NewRecorder()
	handleResponses(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d: %s", rr.Code, rr.Body.String())
	}
	raw := rr.Body.String()
	if strings.Contains(raw, "[DONE]") {
		t.Fatalf("unexpected [DONE] marker in /v1/responses stream:\n%s", raw)
	}

	events := parseSSEEvents(t, raw)
	wantOrder := []string{
		"response.created",
		"response.in_progress",
		"response.output_item.added",
		"response.output_text.delta",
		"response.output_text.delta",
		"response.output_text.delta",
		"response.output_item.done",
		"response.completed",
	}
	if len(events) != len(wantOrder) {
		t.Fatalf("got %d events, want %d: %+v", len(events), len(wantOrder), events)
	}
	for i, ev := range events {
		if ev.event != wantOrder[i] {
			t.Fatalf("event[%d] = %q, want %q", i, ev.event, wantOrder[i])
		}
		var meta struct {
			SequenceNumber int `json:"sequence_number"`
		}
		if err := json.Unmarshal([]byte(ev.data), &meta); err != nil {
			t.Fatalf("event[%d] invalid JSON: %v", i, err)
		}
		if meta.SequenceNumber != i {
			t.Fatalf("event[%d] sequence_number = %d, want %d", i, meta.SequenceNumber, i)
		}
	}

	completedData := events[len(events)-1].data
	usageIdx := strings.Index(completedData, `"usage":`)
	outputIdx := strings.Index(completedData, `"output":`)
	if usageIdx < 0 || outputIdx < 0 || usageIdx >= outputIdx {
		t.Fatalf("expected usage before output in response.completed, got: %s", completedData)
	}
}

func TestResponses_Streaming_Reasoning(t *testing.T) {
	cases := []struct {
		name      string
		body      string
		header    map[string]string
		wantReas  int
		wantTotal int
	}{
		{
			name:      "reasoning_effort",
			body:      `{"model":"r1","stream":true,"input":"think","reasoning":{"effort":"medium"},"max_output_tokens":4,"mock":{"ttft_ms":0,"chunk_interval_ms":0,"tokens_per_chunk_min":1,"tokens_per_chunk_max":1}}`,
			wantReas:  2,
			wantTotal: 4,
		},
		{
			name:      "explicit_header",
			body:      `{"model":"r1","stream":true,"input":"think","mock":{"output_tokens":5,"ttft_ms":0,"chunk_interval_ms":0,"tokens_per_chunk_min":2,"tokens_per_chunk_max":2}}`,
			header:    map[string]string{"X-Mock-Reasoning-Tokens": "3"},
			wantReas:  3,
			wantTotal: 5,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(tc.body))
			for k, v := range tc.header {
				req.Header.Set(k, v)
			}
			rr := httptest.NewRecorder()
			handleResponses(rr, req)

			if rr.Code != http.StatusOK {
				t.Fatalf("expected 200 OK, got %d: %s", rr.Code, rr.Body.String())
			}
			events := parseSSEEvents(t, rr.Body.String())
			sawReasoning := false
			sawText := false
			for _, ev := range events {
				if ev.event == "response.reasoning_text.delta" {
					if sawText {
						t.Fatalf("reasoning delta appeared after output_text delta")
					}
					sawReasoning = true
				}
				if ev.event == "response.output_text.delta" {
					sawText = true
				}
			}
			if !sawReasoning || !sawText {
				t.Fatalf("expected both reasoning and output_text deltas, sawReasoning=%v sawText=%v", sawReasoning, sawText)
			}

			var completed struct {
				Response responsesObject `json:"response"`
			}
			if err := json.Unmarshal([]byte(events[len(events)-1].data), &completed); err != nil {
				t.Fatalf("decode response.completed: %v", err)
			}
			if completed.Response.Usage == nil ||
				completed.Response.Usage.OutputTokens != tc.wantTotal ||
				completed.Response.Usage.OutputTokensDetails.ReasoningTokens != tc.wantReas {
				t.Fatalf("unexpected usage: %+v", completed.Response.Usage)
			}
			if len(completed.Response.Output) != 2 ||
				completed.Response.Output[0].Type != "reasoning" ||
				completed.Response.Output[1].Type != "message" {
				t.Fatalf("unexpected output items: %+v", completed.Response.Output)
			}
		})
	}
}

func TestGracefulShutdown_DrainsInFlightStreamAndFailsReadiness(t *testing.T) {
	var draining atomic.Bool
	srv := &http.Server{Handler: newMux(&draining)}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	baseURL := "http://" + ln.Addr().String()

	ctx, cancel := context.WithCancel(context.Background())
	serveDone := make(chan error, 1)
	go func() {
		serveDone <- serve(ctx, ln, srv, &draining, 150*time.Millisecond, 5*time.Second)
	}()

	// Before shutdown, /v1/models returns 200.
	resp, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		cancel()
		t.Fatalf("GET /v1/models before shutdown: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		cancel()
		t.Fatalf("expected 200 before shutdown, got %d", resp.StatusCode)
	}

	// Start a slow streaming /v1/responses request (~200ms).
	streamBody := `{"model":"test-model","stream":true,"input":"drain","max_output_tokens":4,` +
		`"mock":{"ttft_ms":0,"chunk_interval_ms":50,"tokens_per_chunk_min":1,"tokens_per_chunk_max":1}}`
	streamResp, err := http.Post(baseURL+"/v1/responses", "application/json", strings.NewReader(streamBody))
	if err != nil {
		cancel()
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer streamResp.Body.Close()

	// Wait until the first SSE event arrives so the request is definitely in flight.
	reader := bufio.NewReader(streamResp.Body)
	firstLine, err := reader.ReadString('\n')
	if err != nil {
		cancel()
		t.Fatalf("read first SSE line: %v", err)
	}

	// Trigger graceful shutdown.
	cancel()

	// During the drain delay, /v1/models must return 503.
	deadline := time.Now().Add(100 * time.Millisecond)
	saw503 := false
	for time.Now().Before(deadline) {
		r, getErr := http.Get(baseURL + "/v1/models")
		if getErr == nil {
			r.Body.Close()
			if r.StatusCode == http.StatusServiceUnavailable {
				saw503 = true
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !saw503 {
		t.Fatalf("expected /v1/models to return 503 during drain")
	}

	rest, err := io.ReadAll(reader)
	if err != nil {
		t.Fatalf("read remainder of stream during shutdown: %v", err)
	}
	full := firstLine + string(rest)
	if !strings.Contains(full, "event: response.completed") {
		t.Fatalf("in-flight stream did not finish with response.completed:\n%s", full)
	}

	select {
	case err := <-serveDone:
		if err != nil {
			t.Fatalf("serve returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for serve to exit")
	}
}
