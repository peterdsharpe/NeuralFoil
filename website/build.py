"""Build the documentation site: python website/build.py [options for `great-docs build`]

    pip install -r website/requirements.txt     (and Quarto 1.11, from https://quarto.org, and Node.js)
    python website/build.py                     result: website/_site/

Great Docs builds the site from website/great-docs.yml. This script does what it cannot do:

* It runs the tutorials (tutorials/*.ipynb, listed in website/tutorials.yml), and writes them to website/tutorials/
  with their results, a header, and buttons for Colab and download. It also writes the gallery there.
* It lets all pages use the installed NeuralFoil. Great Docs would use the one in this repository, but readers have
  the one from PyPI. Only the API reference describes the code of this repository.
* It writes the network for the live airfoil on the front page, and checks its JavaScript and its search for less
  drag against Python.
* It copies the figures that the README shows, too.
* It runs pages again if the version of NeuralFoil or AeroSandbox has changed, not only if the page has.
* It lets links to files on GitHub lead to the version that the site shows, given by the environment variable REF.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient

WEBSITE = Path(__file__).resolve().parent
REPOSITORY = WEBSITE.parent
PAGES = WEBSITE / "tutorials"  # Written by this script, like everything in the next three
FIGURES = WEBSITE / "figures"
DOWNLOADS = WEBSITE / "downloads"
CACHE = WEBSITE / "_cache"
ADDRESS = "https://peterdsharpe.github.io/NeuralFoil/tutorials/"
COLAB = "https://colab.research.google.com/github/peterdsharpe/NeuralFoil/blob/main/tutorials/"
VERSIONS = " ".join(f"{name} {version(name)}" for name in ("neuralfoil", "aerosandbox"))


def set_up_environment():
    """Pages and tutorials import the installed NeuralFoil, and open no windows."""
    kernel = CACHE / "kernels/python3/kernel.json"
    kernel.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    settings = {"argv": command, "display_name": "Python 3", "language": "python"}
    settings["env"] = {"PYTHONPATH": ""}  # Great Docs sets it to the repository
    kernel.write_text(json.dumps(settings))
    os.environ.update(JUPYTER_PATH=str(CACHE), BROWSER="true")


def copy_figures():
    """The figures that are in the repository for its README, or for the paper."""
    FIGURES.mkdir(exist_ok=True)
    for figure in (
        "benchmarking/neuralfoil_point_comparison.svg",
        "media/kulfan_parameterization_illustration.svg",
        "studies/speed_vs_xfoil_at_constant_accuracy/speed_vs_accuracy_tradeoff.svg",
    ):
        shutil.copy(REPOSITORY / figure, FIGURES)


def write_live_airfoil():
    """Write what the live airfoil on the front page needs, and check that it agrees with the package."""
    subprocess.run([sys.executable, WEBSITE / "live/live.py"], check=True)
    subprocess.run(["node", WEBSITE / "live/test.mjs", sys.executable], check=True)


def forget_old_results():
    """Quarto keeps the results of each page in website/_freeze until the text of the page changes."""
    live_airfoil = (WEBSITE / "live/live.html").read_bytes()
    key = f"{VERSIONS} {hashlib.sha256(live_airfoil).hexdigest()}"
    record = WEBSITE / "_freeze/key.txt"
    if record.parent.exists() and not (record.exists() and record.read_text() == key):
        shutil.rmtree(record.parent)
    record.parent.mkdir(exist_ok=True)
    record.write_text(key)


def run(source):
    """The notebook with its results, and the picture for the top of the page, from the figure named `lead`."""
    key = hashlib.sha256((source.read_text() + VERSIONS).encode()).hexdigest()[:16]
    results, picture = (CACHE / f"tutorials/{source.stem}-{key}{end}" for end in (".ipynb", ".png"))
    if not (results.exists() and picture.exists()):
        print(f"Running {source.relative_to(REPOSITORY)}", flush=True)
        results.parent.mkdir(parents=True, exist_ok=True)
        notebook = nbformat.read(source, 4)
        save = f"lead.savefig({str(picture)!r}, dpi=200, bbox_inches=None)"
        notebook.cells.append(nbformat.v4.new_code_cell(save))
        NotebookClient(
            notebook,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(results.parent)}},
        ).execute()
        notebook.cells.pop()
        nbformat.write(notebook, results)
    return nbformat.read(results, 4), picture


def write_tutorial(topic):
    """Write the page of a tutorial, and return its card for the gallery."""
    source = REPOSITORY / f"tutorials/{topic}.ipynb"
    notebook, picture = run(source)
    shutil.copy(picture, PAGES / f"{topic}.png")
    shutil.copy(source, DOWNLOADS)

    # The first cell: "# Title", "*Question* · minutes · what you need", "![picture](address on the site)", text
    first = notebook.cells[0]
    title, question, facts, alt, address, text = re.fullmatch(
        r"# ([^\n]+)\n\n\*([^\n]+?)\* · ([^\n]+)\n\n!\[([^\n]*)\]\(([^)\n]+)\)\n*(.*)",
        first.source,
        re.S,
    ).groups()
    assert address == f"{ADDRESS}{topic}.png", f"{topic}: the picture must be {ADDRESS}{topic}.png"
    first.source = f"""::: {{.tutorial-bar}}
[{facts}]{{.facts}}
[Open in Colab]({COLAB}{topic}.ipynb){{.btn .btn-primary}}
[Download notebook](../downloads/{topic}.ipynb){{.btn .btn-outline-primary download="{topic}.ipynb"}}
:::

![]({topic}.png){{.lead fig-alt="{alt}"}}

{text}"""
    header = {
        "title": title,
        "description": question,
        "pagetitle": f"{topic.replace('-', ' ').capitalize()}: {title}",  # For search engines
        "image": f"{topic}.png",
        "from": "markdown+lists_without_preceding_blankline",  # As in Jupyter
    }
    front_matter = f"---\n{yaml.safe_dump(header, allow_unicode=True)}---"
    notebook.cells.insert(0, nbformat.v4.new_raw_cell(front_matter))
    nbformat.write(notebook, PAGES / f"{topic}.ipynb")
    return (
        f'<a href="{topic}.html"><img src="{topic}.png" alt="" loading="lazy">'
        f"<b>{title}</b><span>{question}</span><small>{facts.split(' · ')[0]}</small></a>\n"
    )


def write_tutorials():
    """Write all pages listed in website/tutorials.yml, and the gallery."""
    for folder in (PAGES, DOWNLOADS):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    settings = yaml.safe_load((WEBSITE / "tutorials.yml").read_text())
    cards = "".join(write_tutorial(topic) for topic in settings.pop("tutorials"))
    front_matter = f"---\n{yaml.safe_dump(settings, allow_unicode=True)}---"
    gallery = f'{front_matter}\n\n```{{=html}}\n<div class="cards gallery">\n{cards}</div>\n```\n'
    (PAGES / "index.qmd").write_text(gallery)


def pin_links(site):
    """
    Let links to files of this repository lead to the release or commit in REF, not to the newest files.

    Else, once `main` is ahead of the release, readers would get notebooks and scripts for an unreleased NeuralFoil.
    """
    pattern = r"(peterdsharpe/NeuralFoil/(?:blob/|tree/)?)(?:main|HEAD)/"
    link = rf"\g<1>{os.environ.get('REF', 'main')}/"
    for path in site.rglob("*"):
        if path.suffix in {".html", ".ipynb", ".json", ".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            path.write_text(re.sub(pattern, link, text), encoding="utf-8")


if __name__ == "__main__":
    set_up_environment()
    copy_figures()
    write_live_airfoil()
    forget_old_results()
    write_tutorials()
    great_docs = Path(sys.executable).with_name("great-docs")
    command = [great_docs, "build", *sys.argv[1:]]
    # For the API reference: else Great Docs mixes the code of this repository with that of the installed package
    environment = os.environ | {"PYTHONPATH": str(REPOSITORY)}
    subprocess.run(command, cwd=REPOSITORY, env=environment, check=True)
    pin_links(WEBSITE / "_site")
