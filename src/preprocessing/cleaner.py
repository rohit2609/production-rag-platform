from __future__ import annotations

import re

from src.schemas import Document, DocumentElement


CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE = re.compile(r"[ \t]+")


class DocumentCleaner:
    def clean(self, document: Document) -> Document:
        seen: set[str] = set()
        cleaned: list[DocumentElement] = []
        for element in document.elements:
            text = self.clean_text(element.text)
            if not text or text in seen:
                continue
            seen.add(text)
            cleaned.append(
                DocumentElement(
                    text=text,
                    element_type=element.element_type,
                    metadata={**element.metadata, "cleaned": True},
                )
            )
        return Document(metadata=document.metadata, elements=cleaned)

    def clean_text(self, text: str) -> str:
        text = CONTROL_CHARS.sub("", text)
        lines = [WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()

