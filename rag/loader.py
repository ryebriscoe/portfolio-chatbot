"""LangChain document loader for the site's content export.

Wraps load_documents (fetch with retries) and adds the two overview pages,
then hands everything on as LangChain Documents for the splitter.
"""

from typing import Callable, Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document as LCDocument

from rag.content import Document, load_documents
from rag.overview import overview_documents


def to_langchain(doc: Document) -> LCDocument:
    """Body text becomes page_content; every front-matter field goes into metadata."""
    return LCDocument(
        id=doc.id,
        page_content=doc.text,
        metadata={
            "id": doc.id, "type": doc.type, "title": doc.title, "url": doc.url,
            "status": doc.status, "term": doc.term, "project": doc.project,
            "repo": doc.repo, "catalog": doc.catalog,
            "tech": list(doc.tech),  # metadata should stay JSON-friendly, so no tuples
        },
    )


class PortfolioLoader(BaseLoader):
    def __init__(self, source: str, fetch: Callable[[str], str] | None = None):
        self.source = source  # a URL or a local path to chatbot-content.json
        self.fetch = fetch

    def lazy_load(self) -> Iterator[LCDocument]:
        docs = load_documents(self.source, fetch=self.fetch)
        # Overviews are built from the site pages, so they need the full list first.
        for doc in docs + overview_documents(docs):
            yield to_langchain(doc)
