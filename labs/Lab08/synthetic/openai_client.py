"""OpenAI Responses API client using structured JSON output."""


def generate(api_key, model, system_prompt, user_prompt, schema):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=90, max_retries=0)
    result = client.responses.create(
        model=model,
        input=[{'role': 'system', 'content': system_prompt},
               {'role': 'user', 'content': user_prompt}],
        text={'format': {'type': 'json_schema', 'name': 'banking_examples',
                         'strict': True, 'schema': schema}},
    )
    if not result.output_text:
        raise ValueError('OpenAI returned no structured output.')
    return result.output_text
