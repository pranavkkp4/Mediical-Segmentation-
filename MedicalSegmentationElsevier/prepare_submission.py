"""Stage a self-contained Elsevier source bundle without modifying source files."""
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "MedicalSegmentationArxiv"
CODE = ROOT / "Trustworthy_Medical_Segmentation_code"
HERE = Path(__file__).resolve().parent
OUT = HERE / "submission_source"


def copy_tree_files(source, destination, pattern):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.glob(pattern):
        if item.is_file():
            copy2(item, destination / item.name)


def main():
    (OUT / "sections").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    main_text = (HERE / "main.tex").read_text(encoding="utf-8")
    main_text = main_text.replace("{../MedicalSegmentationArxiv/sections/", "{sections/")
    main_text = main_text.replace("{../MedicalSegmentationArxiv/references}", "{references}")
    main_text = main_text.replace(
        "{{figures/}{../MedicalSegmentationArxiv/}{../Trustworthy_Medical_Segmentation_code/}}",
        "{{figures/}}")
    (OUT / "main.tex").write_text(main_text, encoding="utf-8")
    copy2(SOURCE / "references.bib", OUT / "references.bib")
    copy2(HERE / "highlights.txt", OUT / "highlights.txt")
    copy2(HERE / "cover_letter.txt", OUT / "cover_letter.txt")
    copy2(HERE / "declaration_of_competing_interests.txt",
          OUT / "declaration_of_competing_interests.txt")
    copy2(HERE / "submission_manifest.txt", OUT / "submission_manifest.txt")
    copy2(HERE / "special_issue_cover_letter.md", OUT / "special_issue_cover_letter.md")
    copy_tree_files(SOURCE / "sections", OUT / "sections", "*.tex")
    copy_tree_files(HERE / "sections", OUT / "sections", "*.tex")
    copy_tree_files(SOURCE / "figures", OUT / "figures", "*.pdf")
    copy_tree_files(CODE / "figs", OUT / "figures", "*.pdf")
    copy_tree_files(CODE / "figs", OUT / "figures", "graphical_abstract.png")
    copy2(CODE / "figs" / "graphical_abstract.png", OUT / "graphical_abstract.png")
    readme = ("Self-contained Elsevier submission source. Compile main.tex with "
              "pdflatex, bibtex, pdflatex, pdflatex. Upload highlights.txt and "
              "figures/graphical_abstract.png as separate submission items if requested.\n")
    (OUT / "README.txt").write_text(readme, encoding="utf-8")
    print(f"staged {OUT}")


if __name__ == "__main__":
    main()
