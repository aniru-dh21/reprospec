#!/usr/bin/env bash
# The GitHub Action's logic (see action.yml). Kept in a script so it can be run
# and tested outside GitHub: set the INPUT_* variables and RUNNER_TEMP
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