import pytest

from citation_verified_rag_api.cli import main


@pytest.mark.parametrize("argv", [
    ["eval", "--top-k", "0"],
    ["query", "When was Tarbela Dam completed?", "--top-k", "-1"],
    ["serve", "--port", "70000"],
    ["serve", "--port", "0"],
])
def test_cli_rejects_out_of_range_numbers(argv):
    # argparse exits with code 2 and a usage message; previously these
    # reached the pipeline/uvicorn and failed with a traceback.
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
