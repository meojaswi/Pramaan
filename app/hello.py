from groq import Groq

from app.config import settings


def main() -> None:
    client = Groq(api_key=settings.groq_api_key)
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": "In one sentence, what is fact-checking?"}],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()