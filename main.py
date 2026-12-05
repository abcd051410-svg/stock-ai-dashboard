from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI
import os, json, re, base64
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
templates = Jinja2Templates(directory="templates")
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))

STOCK_PROMPT = """당신은 전문 주식 분석가입니다.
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
}}"""

CHART_PROMPT = """이 이미지는 최근 일봉 차트야. 수석 기술적 분석가가 되어 4가지 관점으로 진단해 줘.
1. 기세 분석
2. 지형과 패턴
3. 함정 수사
4. 최종 작전 지시 (적정 매수가, 목표 매도가, 기계적 손절가, 100점 만점 점수)
보기 좋게 답변하고 마지막에 JSON도 포함해줘.
{{"fair_buy_price":"숫자","target_price":"숫자","stop_loss":"숫자","score":숫자}}"""

VALUE_PROMPT = """너는 워런 버핏이야. 아래 조건에 맞는 미국 주식 5개를 발굴해 줘.
1. 최근 3년 평균 ROE 10% 이상
2. 부채비율 80% 이하
3. PBR 1배 미만 + PER 업종 평균보다 20% 이상 낮을 것
4. 배당 수익률 3% 이상
표로 정리하고 저평가 이유를 한 줄씩 설명해줘."""

def ask_ai(prompt, model="meta-llama/llama-3.3-70b-instruct"):
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2048
    )
    return completion.choices[0].message.content

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"mode": "home"})

@app.post("/analyze-stock", response_class=HTMLResponse)
async def analyze_stock(request: Request, ticker: str = Form(...)):
    try:
        text = ask_ai(STOCK_PROMPT.format(ticker=ticker.strip()))
        match = re.search(r'\{.*\}', text, re.DOTALL)
        data = json.loads(match.group()) if match else None
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "stock", "result": data, "ticker": ticker})
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "stock", "error": str(e), "ticker": ticker})

@app.post("/analyze-chart", response_class=HTMLResponse)
async def analyze_chart(request: Request, image: UploadFile = File(...)):
    try:
        image_data = await image.read()
        b64 = base64.b64encode(image_data).decode("utf-8")
        completion = client.chat.completions.create(
            model="meta-llama/llama-3.2-11b-vision-instruct",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": CHART_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:{image.content_type};base64,{b64}"}}
            ]}],
            temperature=0.3,
            max_tokens=2048
        )
        text = completion.choices[0].message.content
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "chart", "chart_result": text})
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "chart", "error": str(e)})

@app.get("/value-investing", response_class=HTMLResponse)
async def value_investing(request: Request):
    try:
        text = ask_ai(VALUE_PROMPT)
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "value", "value_result": text})
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={"mode": "value", "error": str(e)})