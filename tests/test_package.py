import repopilot


def test_package_imports() -> None:
    # Proves the src layout is installed into the venv, not just sitting on disk.
    assert repopilot.__doc__
