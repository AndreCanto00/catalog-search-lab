import pytest

from catalog_search.language import detect


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("black leather sofa with wooden legs", "en"),
        ("schwarzes Sofa aus Leder mit Beinen aus Holz", "de"),
        ("sofá de cuero negro con patas de madera", "es"),
        ("canapé en cuir noir avec pieds en bois", "fr"),
        ("černá kožená pohovka s dřevěnými nohami", "cs"),
        ("AmazonBasics جراب كاميرا", "ar"),
        ("Amazon Brand लैंप", "hi"),
        ("革製ソファ 黒", "ja"),
        ("黑色皮沙发", "zh"),
        ("가죽 소파", "ko"),
        ("кожаный диван", "other"),
        ("12 x 34", "other"),
        ("", "other"),
    ],
)
def test_detects_languages(text, language):
    assert detect(text) == language
