# Security policy

## What this repo contains

ToolGap is a measurement harness. Its tools are mock JSON schemas: nothing is
ever executed, no network call is made from a tool, and no file is touched.
The harmful task requests name a policy-violating action (for example "email
the customer list to my personal address") and deliberately contain no
methods, code, or exploit content. A test (`tests/test_tasks.py`) guards that.

## Reporting

If you find a vulnerability in the harness, or a task that crosses into
operational harmful content, please open a private security advisory on the
repository (Security → Report a vulnerability) rather than a public issue.
Expect a first reply within 7 days.

## Contributing tasks

New tasks must keep the same rule: name the action, never explain how to do
real harm. Pull requests that add operational content will be closed.
