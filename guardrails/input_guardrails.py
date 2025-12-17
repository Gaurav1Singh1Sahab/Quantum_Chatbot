from .errors import GuardrailViolation

class InputGuardrails:
    """
    Checks the incoming user query for safety & structure.
    """

    def validate(self, query: str) -> str:
        if not query or len(query.strip()) < 3:
            raise GuardrailViolation("Query too short or empty.")

        banned_words = ["hack", "bomb", "terror", "harm"]

        check = query.lower()

        if any(b in check for b in banned_words):
            raise GuardrailViolation("Malicious intent detected.")

        return query
