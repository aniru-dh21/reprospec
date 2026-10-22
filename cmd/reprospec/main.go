// Command reprospec captures, compares, and lints ML environment so you can
// answer the daily question: "why do these two machines give different results?"

// Subcommands:

//	reprospec capture [--python PY] [-o FILE]   write a manifest of this environment
//	reprospec diff REFERENCE.json TEST.json     explain, ranked, why two environments differ
//	reprospec doctor [--python PY]              lint this environment for nondeterminism footguns

package main

import (
	_ "embed"
)

// version is overridable at build time: -ldflags "-X main.version=v0.1.0".
var version = "0.1.0-dev"
