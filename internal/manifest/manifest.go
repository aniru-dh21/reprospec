// Package manifest defines reprospec's core data contract: the schema of an
// environment manifest. Everything else in the tool either writes this struct
// (capture) or reads two of them (diff, doctor). Keep this file stable and
// versioned — the manifest is the thing users will commit to git and diff by
// hand, so field order and naming matter.
package manifest

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
)

// SchemaVersion is bumped whenever the manifest layout changes in a way that
// older readers can't handle. diff refuses to compare across incompatible
// major schema versions.
const SchemaVersion = "0.1"

// Manifest is a full capture of an ML environment. The native layers (host,
// gpu) are filled in by Go probes; the Python layers (python, frameworks, env,
// determinism) are produced by py/introspect.py and merged in.
type Manifest struct {
	SchemaVersion string               `json:"schema_version"`
	CapturedAt    string               `json:"captured_at"`
	Tool          Tool                 `json:"tool"`
	Host          Host                 `json:"host"`
	GPU           GPU                  `json:"gpu"`
	Python        Python               `json:"python"`
	Frameworks    map[string]Framework `json:"frameworks"`
	// Env holds only computation-affecting environment variables, not the whole
	// environment. See capture.ComputationEnvVars for the curated list.
	Env map[string]string `json:"env"`
}

type Tool struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

type Host struct {
	OS    OS     `json:"os"`
	Arch  string `json:"arch"`
	CPU   CPU    `json:"cpu"`
	GlibC string `json:"glibc"`
}

type OS struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	Kernel  string `json:"kernel"`
}

type CPU struct {
	Model   string `json:"model"`
	Cores   int    `json:"cores"`
	Threads int    `json:"threads"`
}

type GPU struct {
	Available     bool     `json:"available"`
	DriverVersion string   `json:"driver_version,omitempty"`
	CUDARuntime   string   `json:"cuda_runtime,omitempty"`  // as reported by nvidia-smi
	CUDAToolkit   string   `json:"cuda_toolkit,omitempty"`  // as reported by nvcc
	CuDNNVersion  string   `json:"cudnn_version,omitempty"` // discovered on the library path
	Devices       []Device `json:"devices,omitempty"`
}

type Device struct {
	Name              string `json:"name"`
	ComputeCapability string `json:"compute_capability"`
	MemoryMB          int    `json:"memory_mb"`
}

type Python struct {
	Executable     string    `json:"executable"`
	Version        string    `json:"version"`
	Implementation string    `json:"implementation"`
	Packages       []Package `json:"packages"`
}

type Package struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// Framework captures a numerically-relevant ML library and the determinism
// state it exposes at rest. Determinism holds free-form key/value flags so we
// can add new ones (per framework) without a schema bump.
type Framework struct {
	Version     string            `json:"version"`
	Build       map[string]string `json:"build,omitempty"`
	Determinism map[string]string `json:"determinism,omitempty"`
}

// Load reads and validates a manifest from disk.
func Load(path string) (*Manifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("%s: not a valid manifest: %w", path, err)
	}
	if m.SchemaVersion == "" {
		return nil, fmt.Errorf("%s: missing schema_version", path)
	}
	return &m, nil
}

// Write serializes a manifest to disk with stable, human-diffable formatting.
// Package lists are sorted so two captures of the same environment produce
// byte-identical files.
func (m *Manifest) Write(path string) error {
	sort.Slice(m.Python.Packages, func(i, j int) bool {
		return m.Python.Packages[i].Name < m.Python.Packages[j].Name
	})
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o644)
}
