import os

import pytest

from translation_gateway import catalogue

from .conftest import ROOT

GOOD = """
[[model]]
id = "opus-mt-de-en"
repository = "Helsinki-NLP/opus-mt-de-en"
revision = "6f6b23ef5ef8a586414ad9d2b7dda64ca5352935"
source = "de"
target = "en"
licence = "Apache-2.0"

[model.files]
"config.json" = "89368ef76ea89581025cdf605caac75b8a22af2c1a90ec57c8a5001f10537eeb"
"model.safetensors" = "5b1a66c79f6e871eb01b8818819e29bbdb6a25139af210b97b6efbf862493b4d"
"source.spm" = "bbd1f495eea99c8e21ae086d9146e0fa7b096c3dfdd9ba07ab8b631889df5c9b"
"target.spm" = "678f2a1177d8389f67b66299762dcc4fc567e89b07e212ba91b0c56daecf47ce"
"tokenizer_config.json" = "51c3c3260d27cb7c4d11d0c53752b8fe87f2367129d7636fa917ce588b97306c"
"vocab.json" = "0d70d89fee4a8b4ef99a56d712163baadcabd5600a597f71515547ee70306329"
"""


def test_the_models_of_the_image():
    models = catalogue.load(os.path.join(ROOT, "models.toml"))
    assert [m.id for m in models] == ["opus-mt-de-en"]
    model = models[0]
    assert (model.repository, model.source, model.target) == ("Helsinki-NLP/opus-mt-de-en", "de", "en")
    names = dict(model.files)
    assert set(catalogue.REQUIRED_FILES) <= set(names)
    assert not any(catalogue.PICKLED.fullmatch(name) for name in names)


def test_a_second_model_needs_no_code():
    second = GOOD.replace("opus-mt-de-en", "opus-mt-en-de").replace('source = "de"', 'source = "en"')
    second = second.replace('target = "en"', 'target = "de"')
    models = catalogue.parse(GOOD + second)
    assert [(m.id, m.source, m.target) for m in models] == [
        ("opus-mt-de-en", "de", "en"),
        ("opus-mt-en-de", "en", "de"),
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.replace('id = "opus-mt-de-en"', 'id = "Opus MT"'), "`id` 'Opus MT' does not match"),
        (lambda t: t.replace('revision = "6f6b23ef', 'revision = "main'), "`revision`"),
        (lambda t: t.replace('licence = "Apache-2.0"\n', ""), "`licence` must be a non-empty string"),
        (lambda t: t.replace('"source.spm" = "bbd1', '"source.spm" = "BBD1'), "SHA-256 of source.spm"),
        (lambda t: t.replace('"vocab.json"', '"../vocab.json"'), "must be a plain file name"),
        (lambda t: t.replace('"target.spm" =', '"other.spm" ='), "`files` lacks target.spm"),
        (lambda t: t + t, "listed more than once"),
        (lambda t: t.replace('"model.safetensors"', '"pytorch_model.bin"'), "pytorch_model.bin holds pickled weights"),
        (lambda t: t + '"model.ckpt" = "' + "0" * 64 + '"\n', "model.ckpt holds pickled weights"),
        (lambda t: "", "no \\[\\[model\\]\\] table"),
        (lambda t: t.replace("[model.files]", "[model.files"), "models.toml: "),
    ],
)
def test_invalid_catalogues(change, message):
    with pytest.raises(ValueError, match=message):
        catalogue.parse(change(GOOD))
