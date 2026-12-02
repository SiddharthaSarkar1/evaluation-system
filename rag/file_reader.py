import re
from pathlib import Path
from typing import List
from pymupdf import open

def extract_paragraphs(pdf_path: str | Path) -> List[str]:
    """
    This function takes a pdf path and return an array of its paragraphs
    """
    doc = open(pdf_path)
    paragraphs = []

    for page in doc:

        # get blocks from the page
        blocks = page.get_text("blocks")

        # sort blocks from top to bottom
        blocks = sorted(blocks, key=lambda b:(b[1], b[0]))

        for block in blocks:
            text = block[4]

            # Replace line breaks inside a paragraph with spaces
            text = re.sub(r"\r+", " ", text).strip()

            if text:
                paragraphs.append(text)


    return paragraphs


# Test
# print(extract_paragraphs("../pdfs/penguins_data.pdf"))
# print(len(extract_paragraphs("../pdfs/penguins_data.pdf")))

            