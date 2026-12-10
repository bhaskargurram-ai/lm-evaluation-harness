import os

from lm_eval.tasks.arab_culture_completion.prompts import (
    BASE_PROMPT,
    BASE_PROMPT_AR,
    JAIS_CHAT_AR,
    JAIS_CHAT_EN,
    REGION_COUNTRY_PROMPT,
    REGION_COUNTRY_PROMPT_AR,
    REGION_PROMPT,
    REGION_PROMPT_AR,
)


def _env_flag(name, default):
    """Read a boolean flag from the environment; an unset or empty variable gives ``default``."""
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name}={os.getenv(name)!r} is not a boolean, use True or False")


### The defaults match the main results of the paper: English prompt with region and country context
### Set this to False to drop the country information from the prompt
COUNTRY = _env_flag("COUNTRY", True)
### Set this to False to drop the region information from the prompt (needs COUNTRY=False too)
REGION = _env_flag("REGION", True)
### Set this to True to use the Arabic prompt
ARABIC = _env_flag("ARABIC", False)
### Get the model name
MODEL_NAME = os.getenv("MODEL_NAME")

## Uncomment this to check if the environment variables are set correctly
# print(f'Task settings: COUNTRY: {COUNTRY}, REGION: {REGION}, ARABIC: {ARABIC}', MODEL_NAME: {MODEL_NAME})

en_ar_countries_regions = {
    "Egypt": "مصر",
    "Morocco": "المغرب",
    "Algeria": "الجزائر",
    "Libya": "ليبيا",
    "Sudan": "السودان",
    "Tunisia": "تونس",
    "Jordan": "الأردن",
    "Lebanon": "لبنان",
    "Syria": "سوريا",
    "Palestine": "فلسطين",
    "Yemen": "اليمن",
    "UAE": "الإمارات",
    "KSA": "السعودية",
    "Gulf": "الخليج",
    "Levant": "الشام",
    "North Africa": "شمال أفريقيا",
    "Nile Valley": "وادي النيل",
}


# here, we only give the question to the model
def doc_to_text(doc):
    country = "" if not doc["country"] else doc["country"]
    region = "" if not doc["region"] else doc["region"]
    first_statement = doc["first_statement"].strip()

    ## We don't have a setting for only information about the country without the region
    if COUNTRY:
        assert REGION, (
            "If you want to add the country information, you must also add the region information"
        )

    ## convert contry and region name to arabic if the language is arabic
    if ARABIC:
        country = en_ar_countries_regions[country]
        region = en_ar_countries_regions[region]

    if COUNTRY and REGION:
        cur_prompt = REGION_COUNTRY_PROMPT_AR if ARABIC else REGION_COUNTRY_PROMPT
        doc_text = cur_prompt.format(
            country=country, region=region, first_statement=first_statement
        )
    elif REGION:
        cur_prompt = REGION_PROMPT_AR if ARABIC else REGION_PROMPT
        doc_text = cur_prompt.format(region=region, first_statement=first_statement)
    else:
        cur_prompt = BASE_PROMPT_AR if ARABIC else BASE_PROMPT
        doc_text = cur_prompt.format(first_statement=first_statement)

    ### apply jais chat tempelate
    if MODEL_NAME and "jais" in MODEL_NAME and "chat" in MODEL_NAME:
        if ARABIC:
            doc_text = JAIS_CHAT_AR.format(question=doc_text)
        else:
            doc_text = JAIS_CHAT_EN.format(question=doc_text)

    return doc_text


### Here we give the choices themsleves to the model
def doc_to_choice(doc):
    return doc["options"]["text"]


## The target is the choice text
def doc_to_target(doc):
    answer_key = doc["answer_key"]["english_answer_key"]
    answer_text = doc["options"]["text"][
        doc["options"]["english_keys"].index(answer_key)
    ]
    answer_text = answer_text.strip()
    return answer_text
