from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI
import os
import json
import re
import base64
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

STOCK_PROMPT = """
당신은 전문 주식 분석가입니다.
종목: {ticker}

반드시 아래 JSON 형식으로만 답변하세요.

{{
  "name": "종목 이름",
  "current_price": "현재가 (숫자만)",
  "currency": "KRW 또는 USD",
  "fair_buy_price": "적정 매수가 (숫자만)",
  "target_price": "목표 매도가 (숫자만)",
  "stop_loss": "기계적 손절가 (숫자만)",
  "expected_return": "기대수익 % (숫자만)",
  "expected_loss": "예상손실 % (숫자만)",
  "risk_reward": "손익비 (숫자만)",
  "score": 0부터 100 사이 정수,
  "score_reason": ["근거1", "근거2", "근거3", "근거4"],
  "summary": "한 줄 핵심 요약"
}}
"""

CHART_PROMPT = """
이 이미지는 최근 일봉 차트야. 내가 수석 기술적 분석가가 되어 다음 4가지 관점에서 이 차트를 종합적으로 진단해 줘.

1. 기세 분석: 현재 캔들의 모양과 거래량, 이동평균선의 배열을 볼 때 지금 기세가 상승세야, 하락세야?
2. 지형과 패턴: 눈에 띄는 지지 및 저항선 가격을 짚어주고, 혹시 쌍바닥이나 삼각형 수렴 같은 중요한 패턴이 보이는지 알려줘.
3. 함정 수사: 지금의 움직임이 혹시 개미를 유혹하는 가짜 신호일 가능성은 없어? 거래량과 보조지표를 통해 검증해 줘.
4. 최종 작전 지시: 위 분석을 종합해서 나에게 적정 매수가, 목표 매도가, 기계적 손절가를 숫자로 딱 정해주고, 이 매매의 추천 점수를 100점 만점으로 평가해 줘.

답변은 보기 좋게 마크다운으로 작성하고, 마지막에 반드시 아래 JSON도 포함해줘.

{{
  "fair_buy_price": "숫자",
  "target_price": "숫자",
  "stop_loss": "숫자",
  "score": 숫자
}}
"""

VALUE_PROMPT = """
너는 가치 투자의 대가 워런 버핏이야. 현재 미국 주식 시장에서 아래 알고리즘 조건에 맞는 종목 5개를 발굴해 줘.

1. 수익성: 최근 3년 평균 ROE가 10% 이상일 것
2. 안전성: 부채비율이 80% 이하로 매우 건전할 것
3. 가격: PBR이 1배 미만이며, PER이 동일 업종 평균보다 20% 이상 낮을 것
4. 배당: 주주 환원을 위해 배당 수익률이 3% 이상인 기업

위 종목들을 표로 정리하고, 가치투자자의 입장에서 저평가 이유를 한 줄씩 설명해줘.
"""

def ask_ai(prompt: str, model: str = "meta-llama/llama-3.3-70b-instruct:free"):
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2048
    )
    return completion.choices[0].message.content

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"mode": "home"}
    )

@app.post("/analyze-stock", response_class=HTMLResponse)
async def analyze_stock(request: Request, ticker: str = Form(...)):
    try:
        prompt = STOCK_PROMPT.format(ticker=ticker.strip())
        text = ask_ai(prompt)
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        data = json.loads(json_match.group()) if json_match else None
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "stock", "result": data, "ticker": ticker}
        )
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "stock", "error": str(e), "ticker": ticker}
        )

@app.post("/analyze-chart", response_class=HTMLResponse)
async def analyze_chart(request: Request, image: UploadFile = File(...)):
    try:
        image_data = await image.read()
        image_base64 = base64.b64encode(image_data).decode("utf-8")

        completion = client.chat.completions.create(
            model="meta-llama/llama-3.2-11b-vision-instruct:free",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": CHART_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{image.content_type};base64,{image_base64}"}}
                ]
            }],
            temperature=0.3,
            max_tokens=2048
        )
        text = completion.choices[0].message.content

        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        extra = json.loads(json_match.group()) if json_match else {}

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "chart", "chart_result": text, "extra": extra}
        )
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "chart", "error": str(e)}
        )

@app.get("/value-investing", response_class=HTMLResponse)
async def value_investing(request: Request):
    try:
        text = ask_ai(VALUE_PROMPT)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "value", "value_result": text}
        )
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"mode": "value", "error": str(e)}
        )