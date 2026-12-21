#!/usr/bin/env bash
# The GitHub Action's logic (see action.yml). Kept in a script so it can be run
# and tested outside GitHub: set the INPUT_* variables and RUNNER_TEMP,
# GITHUB_ACTION_PATH, GITHUB_OUTPUT and GITHUB_STEP_SUMMARY yourself.
#
# Written for bash 3.2, the version macOS ships.
set -euo pipefail

output="${INPUT_OUTPUT:-reprospec.json}"
reference="${INPUT_REFERENCE:-}"
fail_on="${INPUT_FAIL_ON:-critical}"
doctor="${INPUT_DOCTOR:-true}"
doctor_fail_on="${INPUT_DOCTOR_FAIL_ON:-error}"
summary="${GITHUB_STEP_SUMMARY:-/dev/null}"
outputs="${GITHUB_OUTPUT:-/dev/null}"

case "$fail_on" in critical|high|medium|low|never) ;; *)
  echo "::error::fail-on must be critical, high, medium, low or never (got '$fail_on')"; exit 2 ;;
esac
case "$doctor_fail_on" in error|warning|info|never) ;; *)
  echo "::error::doctor-fail-on must be error, warning, info or never (got '$doctor_fail_on')"; exit 2 ;;
esac

# A mistyped reference path should fail before a minute of installing.
if [ -n "$reference" ] && [ ! -f "$reference" ]; then
  echo "::error::Reference manifest not found: $reference. Capture one from a known-good run and commit it."
  echo "diff=skipped" >> "$outputs"
  exit 2
fi

# Install reprospec from the action's own files into a private virtualenv, so
# the version always matches the tag the workflow pinned and nothing is added
# to the environment being inspected.
echo "::group::Install reprospec"
venv="${RUNNER_TEMP:-/tmp}/reprospec-action"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install --quiet --disable-pip-version-check "$GITHUB_ACTION_PATH"
"$venv/bin/reprospec" --version
echo "::endgroup::"
reprospec="$venv/bin/reprospec"

# Capture. ${INPUT_PYTHON:+...} adds --python only when an interpreter was given.
"$reprospec" capture ${INPUT_PYTHON:+--python "$INPUT_PYTHON"} -o "$output"
echo "manifest=$output" >> "$outputs"

failed=0
{
  echo "## reprospec"
  echo
} >> "$summary"

if [ "$doctor" = "true" ]; then
  set +e
  doctor_report="$("$reprospec" doctor --manifest "$output" --all --fail-on "$doctor_fail_on")"
  doctor_status=$?
  set -e
  echo "$doctor_report"
  # The job summary gets the Markdown version of the same report.
  "$reprospec" doctor --manifest "$output" --format markdown --fail-on never >> "$summary"
  echo >> "$summary"
  if [ "$doctor_status" -ne 0 ]; then
    echo "::error::reprospec doctor found problems at or above '$doctor_fail_on' (see the job summary)"
    failed=1
  fi
fi

if [ -n "$reference" ]; then
  set +e
  diff_report="$("$reprospec" diff "$reference" "$output" --fail-on "$fail_on")"
  diff_status=$?
  set -e
  echo "$diff_report"
  "$reprospec" diff "$reference" "$output" --format markdown --fail-on never >> "$summary"
  if [ "$diff_status" -eq 0 ]; then
    # Exit 0 can still mean lower-impact differences; report what was found.
    # A here-string, not a pipe: in pipefail mode, grep -q exiting early can
    # make "echo | grep -q" fail even when the line matches.
    if grep -q "^No differences.$" <<< "$diff_report"; then
      echo "diff=same" >> "$outputs"
    else
      echo "diff=different" >> "$outputs"
    fi
  else
    echo "diff=different" >> "$outputs"
    if [ "$diff_status" -eq 1 ]; then
      echo "::error::The environment differs from $reference at or above '$fail_on' (see the job summary)"
    fi
    failed=1
  fi
else
  echo "diff=skipped" >> "$outputs"
fi

exit "$failed"