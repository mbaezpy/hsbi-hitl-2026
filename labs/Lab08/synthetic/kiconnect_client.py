"""KI:connect OpenAI-compatible Chat Completions client."""

BASE_URL = 'https://chat.kiconnect.nrw/api/v1'


def generate(api_key, model, system_prompt, user_prompt, schema):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=90, max_retries=0)
    messages = [{'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}]
    try:
        result = client.chat.completions.create(
            model=model, messages=messages,
            response_format={'type': 'json_schema', 'json_schema': {
                'name': 'banking_examples', 'strict': True, 'schema': schema}})
    except Exception as error:
        # Some KI:connect models support JSON objects but not JSON Schema.
        message = str(error).lower()
        if getattr(error, 'status_code', None) not in (400, 422) or not any(
            term in message for term in ('response_format', 'json_schema', 'json schema')
        ):
            raise
        result = client.chat.completions.create(model=model, messages=messages,
                                                response_format={'type': 'json_object'})
    if not result.choices or not result.choices[0].message.content:
        raise ValueError('KI:connect returned no message content.')
    return result.choices[0].message.content
