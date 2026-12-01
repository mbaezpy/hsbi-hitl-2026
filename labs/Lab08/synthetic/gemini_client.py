"""Gemini OpenAI-compatible Chat Completions client."""

BASE_URL = 'https://generativelanguage.googleapis.com/v1beta/openai/'


def generate(api_key, model, system_prompt, user_prompt, schema):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=90, max_retries=0)
    result = client.chat.completions.create(
        model=model,
        messages=[{'role': 'system', 'content': system_prompt},
                  {'role': 'user', 'content': user_prompt}],
        response_format={'type': 'json_schema', 'json_schema': {
            'name': 'banking_examples', 'strict': True, 'schema': schema}},
    )
    if not result.choices or not result.choices[0].message.content:
        raise ValueError('Gemini returned no message content.')
    return result.choices[0].message.content
