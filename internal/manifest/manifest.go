// Package manifest defines reprospec's core data contract: the schema of an
// environment manifest. Everything else in the tool either writes this struct
// (capture) or reads two of them (diff, doctor). Keep this file stable and
// versioned — the manifest is the thing users will commit to git and diff by
// hand, so field order and naming matter.

package manifest

// SchemaVersion is bumped whenever the manifest layout changes in a way that
// older readers can't handle. diff refuses to compare across incompatible
// major schema versions.
const SchemaVersion = "0.1"
