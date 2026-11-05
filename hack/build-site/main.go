// build-site writes site/ for GitHub Pages: index-v2.json, the variant files
// it names and their history.json, from catalog.yaml, models/ and git history.
// A minimal model-catalog build: no schema check, reports or tuning.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"sigs.k8s.io/yaml"
)

const (
	v2      = "catalog.swiss/v2"
	siteDir = "site"
)

var (
	variantPath = regexp.MustCompile(`^models/[^/]+/[^/]+\.yaml$`)
	httpURL     = regexp.MustCompile(`(?i)^https?://`)
	githubRepo  = regexp.MustCompile(`^https://github\.com/([^/]+/[^/]+?)/?$`)
)

type settings struct {
	Site string `json:"site"`
	Repo string `json:"repo"`
	Raw  string `json:"raw"`
}

type index struct {
	APIVersion string  `json:"apiVersion"`
	Site       string  `json:"site,omitempty"`
	Repo       string  `json:"repo,omitempty"`
	Raw        string  `json:"raw,omitempty"`
	Commit     string  `json:"commit,omitempty"`
	Count      int     `json:"count"`
	Models     []model `json:"models"`
}

type model struct {
	Name           string    `json:"name"`
	DisplayName    string    `json:"displayName,omitempty"`
	Description    string    `json:"description,omitempty"`
	Family         string    `json:"family,omitempty"`
	Series         string    `json:"series,omitempty"`
	Tags           []string  `json:"tags,omitempty"`
	Deprecated     any       `json:"deprecated,omitempty"`
	Source         any       `json:"source,omitempty"`
	Quantization   string    `json:"quantization,omitempty"`
	DefaultVariant string    `json:"defaultVariant,omitempty"`
	Reports        []string  `json:"reports"`
	Origins        any       `json:"origins,omitempty"`
	Tuning         []any     `json:"tuning"`
	Variants       []variant `json:"variants"`
}

type variant struct {
	ID          string `json:"id"`
	Version     string `json:"version"`
	ReleaseDate string `json:"releaseDate,omitempty"`
	Commit      string `json:"commit,omitempty"`
	Path        string `json:"path"`
	Digest      string `json:"digest"`
	History     string `json:"history"`
	ServedName  string `json:"servedName,omitempty"`
	Engine      string `json:"engine"`
	Description string `json:"description,omitempty"`
	Link        string `json:"link,omitempty"`
	Chart       any    `json:"chart"`
	Image       any    `json:"image,omitempty"`
	Requires    any    `json:"requires"`
	Deprecated  any    `json:"deprecated,omitempty"`
	Replaces    string `json:"replaces,omitempty"`
}

type revision struct {
	Version     string `json:"version"`
	ReleaseDate string `json:"releaseDate,omitempty"`
	Commit      string `json:"commit,omitempty"`
	Digest      string `json:"digest"`
	Subject     string `json:"subject,omitempty"`
}

type deletion struct {
	Commit  string `json:"commit,omitempty"`
	Subject string `json:"subject,omitempty"`
}

// Revisions are kept oldest first and written newest first.
type history struct {
	Model     string     `json:"model"`
	ID        string     `json:"id"`
	Path      string     `json:"path"`
	Revisions []revision `json:"revisions"`
	Deleted   *deletion  `json:"deleted,omitempty"`
}

func main() {
	if err := build(); err != nil {
		fmt.Fprintln(os.Stderr, "build-site:", err)
		os.Exit(1)
	}
}

func build() error {
	top, err := git("rev-parse", "--show-toplevel")
	if err != nil {
		return err
	}
	if err := os.Chdir(strings.TrimSpace(string(top))); err != nil {
		return err
	}
	var s settings
	if b, err := os.ReadFile("catalog.yaml"); err != nil {
		return err
	} else if err := yaml.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("catalog.yaml: %w", err)
	}
	hs, last, err := gitHistory()
	if err != nil {
		return err
	}
	idx := index{APIVersion: v2, Site: withSlash(s.Site), Repo: strings.TrimRight(s.Repo, "/"), Raw: rawBase(s), Commit: last, Models: []model{}}
	if err := os.RemoveAll(siteDir); err != nil {
		return err
	}

	dirs, err := os.ReadDir("models")
	if err != nil {
		return err
	}
	for _, d := range dirs {
		if !d.IsDir() {
			continue
		}
		name := d.Name()
		m, ok, err := readModel(name)
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		files, err := os.ReadDir(path.Join("models", name))
		if err != nil {
			return err
		}
		for _, f := range files {
			if f.IsDir() || !strings.HasSuffix(f.Name(), ".yaml") || f.Name() == "metadata.yaml" {
				continue
			}
			rel := path.Join("models", name, f.Name())
			body, err := os.ReadFile(rel)
			if err != nil {
				return err
			}
			var v variant
			if ok, err := decode(body, "Variant", &v); err != nil {
				return fmt.Errorf("%s: %w", rel, err)
			} else if !ok {
				continue
			}
			r := current(hs, rel, v.Version, body)
			v.ReleaseDate, v.Commit, v.Path, v.Digest, v.History = r.ReleaseDate, r.Commit, rel, r.Digest, historyPath(rel)
			if !httpURL.MatchString(v.Link) {
				v.Link = ""
			}
			m.Variants = append(m.Variants, v)
			if err := writeFile(rel, body); err != nil {
				return err
			}
		}
		// A model with no variants is left out: a consumer rejects the whole index otherwise.
		if len(m.Variants) > 0 {
			idx.Models = append(idx.Models, m)
		}
	}
	idx.Count = len(idx.Models)

	if err := writeJSON("index-v2.json", idx); err != nil {
		return err
	}
	for rel, h := range hs {
		out := *h
		out.Revisions = make([]revision, len(h.Revisions))
		for i, r := range h.Revisions {
			out.Revisions[len(h.Revisions)-1-i] = r
		}
		if err := writeJSON(historyPath(rel), out); err != nil {
			return err
		}
	}
	if err := writeFile(".nojekyll", nil); err != nil {
		return err
	}
	fmt.Printf("%s/: %d models, %d histories\n", siteDir, idx.Count, len(hs))
	return nil
}

// readModel reads models/<name>/metadata.yaml; ok is false unless it is v2.
func readModel(name string) (model, bool, error) {
	rel := path.Join("models", name, "metadata.yaml")
	body, err := os.ReadFile(rel)
	if os.IsNotExist(err) {
		return model{}, false, nil
	} else if err != nil {
		return model{}, false, err
	}
	var m model
	ok, err := decode(body, "", &m)
	if err != nil {
		return model{}, false, fmt.Errorf("%s: %w", rel, err)
	}
	m.Name, m.Reports, m.Tuning, m.Variants = name, []string{}, []any{}, nil
	return m, ok, nil
}

// decode unmarshals a v2 file of the given kind into into; ok is false for any other file.
func decode(body []byte, kind string, into any) (bool, error) {
	j, err := yaml.YAMLToJSON(body)
	if err != nil {
		return false, err
	}
	var head struct {
		APIVersion string `json:"apiVersion"`
		Kind       string `json:"kind"`
	}
	if json.Unmarshal(j, &head) != nil || head.APIVersion != v2 || head.Kind != kind {
		return false, nil
	}
	return true, json.Unmarshal(j, into)
}

// gitHistory returns every variant file's revisions on HEAD's first-parent
// chain, deleted files' included, and the last commit to touch models/ or catalog.yaml.
func gitHistory() (map[string]*history, string, error) {
	shallow, err := git("rev-parse", "--is-shallow-repository")
	if err != nil {
		return nil, "", err
	}
	if strings.TrimSpace(string(shallow)) == "true" {
		return nil, "", fmt.Errorf("a shallow clone: histories need the full git history (fetch-depth: 0)")
	}
	log, err := git("log", "--reverse", "--first-parent", "--diff-merges=first-parent", "--no-renames",
		"--name-status", "-z", "--format=%x1e%H%x1f%ct%x1f%s", "--", "models", "catalog.yaml")
	if err != nil {
		return nil, "", err
	}
	hs := map[string]*history{}
	last := ""
	for _, rec := range strings.Split(string(log), "\x1e")[1:] {
		head, rest, _ := strings.Cut(rec, "\x00")
		f := strings.SplitN(head, "\x1f", 3)
		if len(f) != 3 {
			return nil, "", fmt.Errorf("git log: unexpected record %q", head)
		}
		commit, subject := f[0], f[2]
		ct, err := strconv.ParseInt(f[1], 10, 64)
		if err != nil {
			return nil, "", err
		}
		date := time.Unix(ct, 0).UTC().Format(time.DateOnly)
		last = commit
		fields := strings.Split(strings.TrimPrefix(rest, "\n"), "\x00")
		for i := 0; i+1 < len(fields); i += 2 {
			status, rel := fields[i], fields[i+1]
			if !variantPath.MatchString(rel) || path.Base(rel) == "metadata.yaml" {
				continue
			}
			h := hs[rel]
			if status == "D" {
				if h != nil {
					h.Deleted = &deletion{Commit: commit, Subject: subject}
				}
				continue
			}
			body, err := git("cat-file", "blob", commit+":"+rel)
			if err != nil {
				return nil, "", err
			}
			var v variant
			if ok, _ := decode(body, "Variant", &v); !ok {
				continue
			}
			if h == nil {
				h = newHistory(rel)
				hs[rel] = h
			}
			h.Revisions = append(h.Revisions, revision{Version: v.Version, ReleaseDate: date, Commit: commit, Digest: digest(body), Subject: subject})
			h.Deleted = nil
		}
	}
	return hs, last, nil
}

// current is the revision of the working copy's rel: its last commit's, or an
// uncommitted one when the file differs from that.
func current(hs map[string]*history, rel, version string, body []byte) revision {
	h := hs[rel]
	if h == nil {
		h = newHistory(rel)
		hs[rel] = h
	}
	d := digest(body)
	if n := len(h.Revisions); h.Deleted != nil || n == 0 || h.Revisions[n-1].Digest != d {
		h.Revisions = append(h.Revisions, revision{Version: version, Digest: d, Subject: "(uncommitted)"})
		h.Deleted = nil
	}
	return h.Revisions[len(h.Revisions)-1]
}

func newHistory(rel string) *history {
	return &history{Model: strings.Split(rel, "/")[1], ID: strings.TrimSuffix(path.Base(rel), ".yaml"), Path: rel}
}

func git(args ...string) ([]byte, error) {
	var stderr bytes.Buffer
	cmd := exec.Command("git", args...)
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("git %s: %v: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return out, nil
}

func digest(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func historyPath(rel string) string { return strings.TrimSuffix(rel, ".yaml") + ".history.json" }

func withSlash(u string) string {
	if u == "" || strings.HasSuffix(u, "/") {
		return u
	}
	return u + "/"
}

func rawBase(s settings) string {
	if s.Raw != "" {
		return withSlash(s.Raw)
	}
	if m := githubRepo.FindStringSubmatch(s.Repo); m != nil {
		return "https://raw.githubusercontent.com/" + m[1] + "/"
	}
	return ""
}

func writeJSON(rel string, v any) error {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return err
	}
	return writeFile(rel, b.Bytes())
}

func writeFile(rel string, body []byte) error {
	p := filepath.Join(siteDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	return os.WriteFile(p, body, 0o644)
}
