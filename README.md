# 저장 모델 사용법

이 폴더에는 학습 완료 후 최종 pko-T5 모델, 토크나이저, 설정과 평가 결과가 저장된다.

## 프로젝트 모듈로 사용

```python
from config import CONFIG
from model_utils import normalize_sentence

result = normalize_sentence(
    "응 오늘 걔 폼 미쳤던데ㅋㅋ",
    model_dir=str(CONFIG.best_model_dir),
    config=CONFIG,
)
print(result)
```

`normalize_sentence`는 내부적으로 모델 로더를 캐시하므로 같은 Python 프로세스에서는
모델과 토크나이저를 한 번만 불러온다.

## Transformers만 사용

```python
from functools import lru_cache
import torch
from transformers import AutoModelForSeq2SeqLM, T5TokenizerFast

MODEL_PATH = "codex/models/best_model"
PREFIX = "신조어 문장을 일반적인 한국어로 변환: "

@lru_cache(maxsize=1)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = T5TokenizerFast.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
    model.eval()
    return tokenizer, model, device

def normalize(sentence: str) -> str:
    tokenizer, model, device = load_model()
    inputs = tokenizer(PREFIX + sentence, return_tensors="pt", truncation=True).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128, num_beams=4)
    return tokenizer.decode(output[0], skip_special_tokens=True)
```

## 주의사항

- 학습 때와 동일한 입력 접두어를 사용한다.
- CPU에서는 실행되지만 GPU보다 느리다.
- 서버 프로세스마다 캐시는 별도로 생성된다.
- `klue/roberta-base`는 평가용이므로 실제 문장 변환 서비스에는 필요하지 않다.
