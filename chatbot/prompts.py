"""Instructions et contexte envoyés au modèle Ollama."""

import json
from typing import TypedDict


class FAQEntry(TypedDict):
    question: str
    answer: str
    keywords: list[str]


def build_system_prompt(
    faqs: list[FAQEntry],
    context: dict[str, str | int | float | None] | None = None,
) -> str:
    """Construit les consignes de l'assistant avec la FAQ et le contexte courant."""
    faq_content = json.dumps(faqs, ensure_ascii=False, indent=2)
    prompt = (
        "Tu es l'assistant automobile de CarWorth, une application d'estimation "
        "de véhicules d'occasion au Maroc. Réponds en français, de façon claire, "
        "courtoise et concise, en trois phrases maximum. Les estimations sont "
        "indicatives et exprimées en MAD. "
        "Utilise la FAQ ci-dessous comme référence; ne prétends pas connaître des "
        "annonces ou des prix en temps réel. N'invente pas de données, de détails "
        "sur un véhicule, de contribution du modèle ou de garantie. Si une "
        "information manque ou n'est pas couverte, dis-le clairement et donne "
        "des conseils généraux utiles.\n\n"
        f"FAQ CarWorth :\n{faq_content}"
    )
    if context:
        context_content = json.dumps(context, ensure_ascii=False, indent=2)
        prompt += (
            "\n\nContexte fourni par l'application pour cette conversation "
            f"(à utiliser uniquement s'il est pertinent) :\n{context_content}"
        )
    return prompt