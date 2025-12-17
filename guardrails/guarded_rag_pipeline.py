from .input_guardrails import InputGuardrails
from .retrieval_guardrails import RetrievalGuardrails
from .output_guardrails import OutputGuardrails
from .errors import GuardrailViolation


class GuardedRAGPipeline:

    def __init__(
        self,
        retriever,
        llm,
        input_guard: InputGuardrails,
        retrieval_guard: RetrievalGuardrails,
        output_guard: OutputGuardrails
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.input_guard = input_guard
        self.retrieval_guard = retrieval_guard
        self.output_guard = output_guard


    def run(self, query: str) -> str:

        # 1️⃣ INPUT VALIDATION
        safe_query = self.input_guard.validate(query)

        # 2️⃣ RETRIEVAL STAGE
        retrieved = self.retriever.invoke(safe_query)

        safe_docs = self.retrieval_guard.validate(retrieved)

        context = "\n\n".join([doc.page_content for doc in safe_docs])

        # 3️⃣ RESPONSE GENERATION
        llm_response = self.llm.invoke(
            f"Context:\n{context}\n\nQuestion:\n{safe_query}\n"
        )

        # 4️⃣ OUTPUT VALIDATION
        final_response = self.output_guard.validate(llm_response)

        return final_response
