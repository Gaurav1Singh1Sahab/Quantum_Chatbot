from .errors import GuardrailViolation
from langchain_core.documents import Document

class RetrievalGuardrails:
    """
    Governs retrieved chunk quality conditions.
    """

    def validate(self, docs: list[Document]) -> list[Document]:
        if not docs:
            raise GuardrailViolation("No relevant documents found.")

        # You can add entropy or cosine similarity thresholds here later
        good_docs = []

        for d in docs:
            if len(d.page_content.strip()) > 20:
                good_docs.append(d)

        if not good_docs:
            raise GuardrailViolation("All retrieved chunks rejected by guardrails.")

        return good_docs
