import subprocess

# The paper's code: never delete, move or force-push these refs.
REPO = "https://github.com/alanarazi7/MulTaBench.git"
PAPER_REFS = {"refs/heads/official-paper-version": "c2b8d9f450f4e45898b729fe9b0f274185ac3498",
              "refs/tags/paper_version^{}": "3bb95079a6146ed35d45187e98bcad5b063273a1"}


def test_the_paper_refs_stay_where_they_are():
    out = subprocess.run(["git", "ls-remote", REPO, *PAPER_REFS], capture_output=True, text=True, check=True).stdout
    assert dict(line.split("\t")[::-1] for line in out.splitlines()) == PAPER_REFS
