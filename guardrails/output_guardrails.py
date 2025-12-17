from .errors import GuardrailViolation

class OutputGuardrails:
    """
    Checks hallucination risk & output sanitization.
    """

    def validate(self, response: str) -> str:

        if not response:
            raise GuardrailViolation("LLM returned empty output.")

        if "I think" in response and "but I'm not sure" in response:
            raise GuardrailViolation("Hallucination pattern detected.")

        if "404" in response:
            raise GuardrailViolation("LLM returned broken answer.")

        return response
