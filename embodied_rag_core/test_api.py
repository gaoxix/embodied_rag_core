#!/usr/bin/env python3
"""
Simple OpenAI API connectivity test for Embodied RAG.
"""
import os
import sys
import asyncio
from openai import AsyncOpenAI


async def test_api_connection():
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")

    print("🔍 API configuration test")
    print("=" * 50)
    print(f"API Key: {'set' if api_key else '❌ missing'}")
    print(f"Base URL: {base_url}")
    print(f"Chat Model: {model}")
    print(f"Embedding Model: {embedding_model}")
    print()

    if not api_key:
        print("❌ OPENAI_API_KEY not set")
        return False

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    try:
        print("🧪 Testing Embedding API...")
        response = await client.embeddings.create(model=embedding_model, input=["test text"])
        print("✅ Embedding API OK")
        print(f"   Vector dimension: {len(response.data[0].embedding)}")
    except Exception as e:
        print(f"❌ Embedding API failed: {e}")
        return False

    try:
        print("\n🧪 Testing Chat API...")
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=10,
        )
        print("✅ Chat API OK")
        print(f"   Response: {response.choices[0].message.content}")
    except Exception as e:
        print(f"❌ Chat API failed: {e}")
        return False

    print("\n🎉 All tests passed. API configuration looks good.")
    return True


def load_env_file():
    env_file = ".env"
    if os.path.exists(env_file):
        print(f"📁 Loading config: {env_file}")
        with open(env_file, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()
    else:
        print(f"⚠️  {env_file} missing, relying on environment variables")


async def main():
    load_env_file()
    success = await test_api_connection()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    asyncio.run(main())
