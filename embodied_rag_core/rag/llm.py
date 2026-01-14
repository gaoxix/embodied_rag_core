from openai import AsyncOpenAI
from .config import Config
import os
import re
import traceback


class LLMInterface:
    """LLM helper used for both semantic forest summaries and QA generation."""

    def __init__(self):
        self.model = Config.LLM["model"]
        self.temperature = Config.LLM["temperature"]
        self.max_tokens = Config.LLM["max_tokens"]
        self.vllm_settings = Config.LLM["vllm_settings"]

        if self.vllm_settings["enabled"]:
            self.model = self.vllm_settings["model"]
            self.client = AsyncOpenAI(
                base_url=self.vllm_settings["api_base"] + "/v1",
                api_key=self.vllm_settings["api_key"],
            )
        else:
            # Allow overriding base URL via environment for self-hosted endpoints
            base_url = os.getenv("OPENAI_BASE_URL")
            api_key = os.getenv("OPENAI_API_KEY")
            self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def generate_response(self, prompt, system_prompt=None):
        if system_prompt is None:
            system_prompt = "You are an AI assistant specialized in spatial QA."

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

    async def generate_answer(self, query, context, query_type):
        """Generate an answer grounded in the retrieved context."""
        prompt = f"""You are answering questions about an embodied environment.
Use the provided context only. If the answer is uncertain, say so.

Query Type: {query_type}
User Query: {query}

Context:
{context}

Respond concisely."""
        return await self.generate_response(prompt)

    async def generate_community_summary(self, objects):
        """Create both a functional name and summary for a group of objects or areas."""
        descriptions = []
        for obj in objects:
            if obj.get("summary"):
                descriptions.append(
                    f"Area: {obj.get('name', 'Unnamed')}\nSummary: {obj.get('summary')}"
                )
            else:
                obj_id = obj.get("id", "Unknown object")
                obj_type = obj.get("type", "object")
                obj_label = obj.get("label", obj_id)
                descriptions.append(f"Object: {obj_label} (Type: {obj_type}, ID: {obj_id})")

        descriptions_text = "\n".join(descriptions)

        prompt = (
            f"Given these objects/areas in a 3D environment:\n"
            f"{descriptions_text}\n\n"
            "Please provide:\n"
            "1. A SHORT functional name that describes the COMBINED purpose of ALL areas/objects\n"
            "   - Use exactly 2-3 words in snake_case format (e.g., art_work_zone, meeting_dining_area)\n"
            "   - The name MUST reflect ALL major functions present\n"
            "   - Do not focus on just one function if multiple exist\n"
            "2. A two-sentence summary that:\n"
            "   - Describes ALL distinct functions in the space\n"
            "   - Mentions the key objects/features from EACH sub-area\n"
            "   - Captures the mixed-use nature if multiple functions exist\n"
            "\n"
            "Format your response EXACTLY as follows (including the <<>> markers):\n"
            "AREA_NAME: <<combined_functional_name_in_snake_case>>\n"
            "AREA_SUMMARY: <<single concise sentence covering ALL functions>>\n"
        )

        response = await self.generate_response(prompt)

        try:
            name_pattern = r"AREA_NAME:[ \t]*(?:<<)?([^>\n]+?)(?:>>)?[ \t]*$"
            summary_pattern = r"AREA_SUMMARY:[ \t]*(?:<<)?(.+?)(?:>>)?[ \t]*$"

            name_match = re.search(name_pattern, response, re.MULTILINE)
            summary_match = re.search(summary_pattern, response, re.MULTILINE | re.DOTALL)

            if not name_match or not summary_match:
                return {"name": "undefined_zone", "summary": "Area containing multiple objects or spaces"}

            name = name_match.group(1).strip().lower()
            summary = summary_match.group(1).strip()

            if not re.match(r"^[a-z0-9_]+$", name):
                name = "undefined_zone"

            return {"name": name, "summary": summary}

        except Exception:
            traceback.print_exc()
            return {"name": "undefined_zone", "summary": "Area containing multiple objects or spaces"}
