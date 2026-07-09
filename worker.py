from openai import OpenAI
import requests


openai_client = OpenAI()


def speech_to_text(audio_binary):
    # Set up Watson Speech-to-Text HTTP API url
    base_url = "https://sn-watson-stt.labs.skills.network"
    api_url = base_url + "/speech-to-text/api/v1/recognize"

    # Set up parameters for our HTTP request
    params = {
        "model": "en-US_Multimedia",
    }

    # Send HTTP POST request
    response = requests.post(
        api_url,
        params=params,
        data=audio_binary
    )

    print("speech-to-text status:", response.status_code)
    print("speech-to-text raw response:", response.text)

    response_json = response.json()

    # Parse response safely
    results = response_json.get("results", [])

    if not results:
        print("No speech-to-text results returned")
        return ""

    text = results[0].get("alternatives", [{}])[0].get("transcript", "")

    print("recognised text:", text)
    return text


def text_to_speech(text, voice="default"):
    # Set up Watson Text-to-Speech HTTP API url
    base_url = "https://sn-watson-tts.labs.skills.network"
    api_url = base_url + "/text-to-speech/api/v1/synthesize?output=output_text.wav"

    # Add voice parameter if the user selected a preferred voice
    if voice != "" and voice != "default":
        api_url += "&voice=" + voice

    # Set headers for HTTP request
    headers = {
        "Accept": "audio/wav",
        "Content-Type": "application/json",
    }

    # Set body of HTTP request
    json_data = {
        "text": text,
    }

    # Send HTTP POST request
    response = requests.post(
        api_url,
        headers=headers,
        json=json_data
    )

    print("text-to-speech status:", response.status_code)
    print("text-to-speech headers:", response.headers)

    return response.content


def openai_process_message(user_message):
    # Set the system prompt for OpenAI API
    prompt = (
        "Act like a personal assistant. You can respond to questions, "
        "translate sentences, summarize news, and give recommendations. "
        "Keep responses concise - 2 to 3 sentences maximum."
    )

    # Call the OpenAI API
    openai_response = openai_client.chat.completions.create(
        model="gpt-5-nano",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ],
        max_completion_tokens=1000,
    )

    print("openai response:", openai_response)

    # Parse response text
    response_text = openai_response.choices[0].message.content

    return response_text