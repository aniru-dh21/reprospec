"""The manifest: reprospec's data contract.

A manifest is a JSON snapshot of an ML environment. `capture` writes one,
`diff` compares two, and `doctor` checks one. Because people commit manifests
to git and read them by hand, the file format follows three rules:

1. Field order is fixed (the order of the dataclass fields below).
2. Lists and maps are sorted, so the same environment always produces a 
   byte-identical file.
3. The file carries a schema version. Readers reject newer major versions and
   ignore unknown fields,so minor additions stay backward compatible.

Only the standard is used, and the code supports Python 3.9. 
"""