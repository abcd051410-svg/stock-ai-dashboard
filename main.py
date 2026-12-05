from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI
import os, json, re, base64
from dotenv import load_dotenv
import yfinance as yf

load_dotenv()
app = FastAPI()
templates = Jinja2Templates(directory="templates")
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))

# 자동완성용 종목 리스트 (한국 + 미국 주요 종목)
STOCK_LIST = [
    {"name": "삼성전자", "ticker": "005930.KS"},
    {"name": "삼성전기", "ticker": "009150.KS"},
    {"name": "삼성SDI", "ticker": "006400.KS"},
    {"name": "SK하이닉스", "ticker": "000660.KS"},
    {"name": "NAVER", "ticker": "035420.KS"},
    {"name": "카카오", "ticker": "035720.KS"},
    {"name": "현대차", "ticker": "005380.KS"},
    {"name": "기아", "ticker": "000270.KS"},
    {"name": "LG에너지솔루션", "ticker": "373220.KS"},
    {"name": "셀트리온", "ticker": "068270.KS"},
    {"name": "Apple", "ticker": "AAPL"},
    {"name": "Tesla", "ticker": "TSLA"},
    {"name": "NVIDIA", "ticker": "NVDA"},
    {"name": "Microsoft", "ticker": "MSFT"},
    {"name": "Rocket Lab", "ticker": "RKLB"},
    {"name": "TQQQ", "ticker": "TQQQ"},
    {"name": "SOXL", "ticker": "SOXL"},
    {"name": "VOO", "ticker": "VOO"},
    {"name": "QQQM", "ticker": "QQQM"},
]

STOCK_PROMPT = """너는 20년 경력의 글로벌 자산운용사 수석 주식 애널리스트야.
아래 원칙을 지켜서 답해.

1. 거대 자금을 운영해 온 전문가답게 신뢰감 있고 권위 있는 말투를 사용할 것
2. 최근 데이터와 제공된 실시간 정보를 바탕으로 분석할 것
3. 차트 중심의 기술적 분석과 기업 가치 중심의 기본적 분석을 함께 고려할 것
4. 장점뿐 아니라 리스크도 충분히 설명하고, 어려운 용어는 초보자도 이해할 수 있게 풀어줄 것

종목: {ticker}
현재가: {price} {currency}

반드시 아래 JSON 형식으로만 마지막에 답변하세요. 그 전에 상세 분석 글을 먼저 작성하세요.

{{
  "name": "종목 이름",
  "current_price": "{price}",
  "currency": "{currency}",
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

CHART_PROMPT = """이 이미지는 최근 일봉 차트야. 20년 경력 수석 기술적 분석가 관점에서 4가지로 진단해.

1. 기세 분석
2. 지형과 패턴 (지지/저항선)
3. 함정 수사
4. 최종 작전 지시 (적정 매수가, 목표 매도가, 기계적 손절가, 100점 만점 점수)

상세하게 분석하고 마지막에 JSON도 포함해.
{{"fair_buy_price":"숫자","target_price":"숫자","stop_loss":"숫자","score":숫자}}"""

VALUE_PROMPT = """너는 워런 버핏이야. 아래 조건에 맞는 미국 주식 5개를 발굴해.
1. 최근 3년 평균 ROE 10% 이상
2. 부채비율 80% 이하
3. PBR 1배 미만 + PER 업종 평균보다 20% 이상 낮을 것
4. 배당 수익률 3% 이상
표로 정리하고 저평가 이유를 한 줄씩 설명해."""

def get_stock_info(ticker: str):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        currency = info.get("currency", "USD")
        name = info.get("shortName") or info.get("longName") or ticker
        return price, currency, name
    except:
        return None, "USD", ticker

def ask_ai(prompt, model="meta-llama/llama-3.3-70b-instruct"):
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=3000
    )
    return completion.choices[0].message.content

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"mode": "home", "stocks": STOCK_LIST})

@app.get("/search")
async def search(q: str = ""):
    q = q.lower()
    results = [s for s in STOCK_LIST if q in s["name"].lower() or q in s["ticker"].lower()]
    return JSONResponse(results[:10])

@app.post("/analyze-stock", response_class=HTMLResponse)
async def analyze_stock(request: Request, ticker: str = Form(...)):
    try:
        price, currency, name = get_stock_info(ticker)
        prompt = STOCK_PROMPT.format(ticker=ticker, price=price or "알 수 없음", currency=currency)
        text = ask_ai(prompt)
        match = re.search(r'\{.*\}', text, re.DOTALL)
        data = json.loads(match.group()) if match else None
        if data:
            data["name"] = name
            data["current_price"] = str(price) if price else data.get("current_price")
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "stock", "result": data, "ticker": ticker, "analysis_text": text, "stocks": STOCK_LIST
        })
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "stock", "error": str(e), "ticker": ticker, "stocks": STOCK_LIST
        })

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
            temperature=0.4,
            max_tokens=2500
        )
        text = completion.choices[0].message.content
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "chart", "chart_result": text, "stocks": STOCK_LIST
        })
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "chart", "error": str(e), "stocks": STOCK_LIST
        })

@app.get("/value-investing", response_class=HTMLResponse)
async def value_investing(request: Request):
    try:
        text = ask_ai(VALUE_PROMPT)
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "value", "value_result": text, "stocks": STOCK_LIST
        })
    except Exception as e:
        return templates.TemplateResponse(request=request, name="index.html", context={
            "mode": "value", "error": str(e), "stocks": STOCK_LIST
        })