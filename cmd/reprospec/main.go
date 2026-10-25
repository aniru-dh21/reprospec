// Command reprospec captures, compares, and lints ML environment so you can
// answer the daily question: "why do these two machines give different results?"

// Subcommands:

//	reprospec capture [--python PY] [-o FILE]   write a manifest of this environment
//	reprospec diff REFERENCE.json TEST.json     explain, ranked, why two environments differ
//	reprospec doctor [--python PY]              lint this environment for nondeterminism footguns

package main

import (
	_ "embed"
	"flag"
	"fmt"
	"os"

	"github.com/aniru-dh21/reprospec/internal/manifest"
)

// version is overridable at build time: -ldflags "-X main.version=v0.1.0".
var version = "0.1.0-dev"

//go:embed py/introspect.py
var introspectSrc []byte

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "capture":
		cmdCapture(os.Args[2:])
	}
}

func cmdCapture(args []string) {
	fs := flag.NewFlagSet("capture", flag.ExitOnError)
	python := fs.String("python", "python3", "interpreter to introspect")
	out := fs.String("o", "", "output file (default: stdout)")
	fs.Parse(args)

	m, err := capture.Run(*python, version, introspectSrc)
	if err != nil {
		// Native layers still captured; warn but continue.
		fmt.Fprintf(os.Stderr, "warning: python introspection failed (%v); "+
			"native layers captured, ML layers omitted\n", err)
	}
	if *out == "" {
		data, _ := marshalStdout(m)
		fmt.Print(data)
		return
	}
	if err := m.Write(*out); err != nil {
		fatal(err)
	}
	fmt.Fprintf(os.Stderr, "wrote %s\n", *out)
}

func marshalStdout(m *manifest.Manifest) (string, error) {
	// Reuse Write's stable formatting by round-tripping through a temp buffer.
	tmp, err := os.CreateTemp("", "reprospec-*.json")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	tmp.Close()
	if err := m.Write(tmp.Name()); err != nil {
		return "", err
	}
	b, err := os.ReadFile(tmp.Name())
	return string(b), err
}

func usage() {
	fmt.Fprint(os.Stderr, `reprospec — capture, compare, and lint ML environments
 
Usage:
  reprospec capture [--python PY] [-o FILE]   Write a manifest of this environment
  reprospec diff REFERENCE.json TEST.json     Explain, ranked, why two environments differ
  reprospec doctor [--python PY]              Lint this environment for nondeterminism footguns
  reprospec version                           Print version
 
Examples:
  reprospec capture -o env.json
  reprospec diff good-run.json bad-run.json
  reprospec doctor
`)
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "error:", err)
	os.Exit(1)
}
