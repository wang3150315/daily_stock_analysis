"""Swiss SIX Exchange (ch / .SW) routing, calendar, news, and signal regression tests."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from data_provider.base import DataFetcherManager, DataFetchError, _market_tag, normalize_stock_code
from data_provider.cross_asset_fetcher import get_configured_symbol_table
from data_provider.us_index_mapping import get_us_stock_yf_symbol, is_us_stock_code
from data_provider.yfinance_fetcher import YfinanceFetcher
from src import market_context
from src.core import trading_calendar as tc
from src.cross_asset_context_prompt import format_cross_asset_context_prompt_section
from src.notification import NotificationService
from src.schemas.cross_asset_context import CrossAssetContext
from src.services.decision_signal_extractor import build_decision_signal_payload_from_report
from src.services.market_symbol_utils import get_suffix_market, normalize_suffix_market_symbol
from src.services.portfolio_service import PortfolioService
from src.services.stock_code_utils import is_code_like, normalize_code, resolve_daily_stock_identity
from src.services.watchlist_service import validate_watchlist_code


SWISS_CODES = ["ABBN.SW", "NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "CHSPI.SW", "SMICHA.SW"]


@pytest.mark.parametrize("code", SWISS_CODES)
def test_swiss_symbol_routing_and_identity(code: str) -> None:
    assert get_suffix_market(code) == "ch"
    assert _market_tag(code) == "ch"
    assert market_context.detect_market(code) == "ch"
    assert tc.get_market_for_stock(code) == "ch"
    assert not is_us_stock_code(code)
    assert get_us_stock_yf_symbol(code) is None
    assert normalize_stock_code(code.lower()) == code
    assert normalize_suffix_market_symbol(code.lower()) == code
    assert YfinanceFetcher()._convert_stock_code(code) == code
    assert is_code_like(code)
    assert normalize_code(code) == code
    assert validate_watchlist_code(code.lower()) == code

    identity = resolve_daily_stock_identity(code)
    assert identity is not None
    assert identity.market == "ch"
    assert identity.normalized_code == code
    assert code[:-3] not in identity.code_candidates


@pytest.mark.parametrize("code", ["ABBN", "NESN", "ABCDEFG.SW", "A-1.SW", "ABC..SW", "中.SW"])
def test_no_implicit_or_malformed_swiss_identity(code: str) -> None:
    assert get_suffix_market(code) is None


def test_malformed_sw_raises_on_normalize_and_watchlist() -> None:
    with pytest.raises(ValueError, match="Invalid SIX Swiss Yahoo symbol"):
        normalize_stock_code("TOOLONG7.SW")
    with pytest.raises(ValueError):
        validate_watchlist_code("TOOLONG7.SW")


def test_swiss_daily_realtime_chip_and_name_isolate_offshore_providers() -> None:
    cn_provider = Mock(name="cn")
    cn_provider.name = "EfinanceFetcher"
    cn_provider.priority = 0
    baostock = Mock(name="baostock")
    baostock.name = "BaostockFetcher"
    baostock.priority = 1
    akshare = Mock(name="akshare")
    akshare.name = "AkshareFetcher"
    akshare.priority = 2
    us_provider = Mock(name="us")
    us_provider.name = "FinnhubFetcher"
    us_provider.priority = 3
    yf = YfinanceFetcher()

    manager = DataFetcherManager(fetchers=[cn_provider, baostock, akshare, us_provider, yf])

    with patch.object(yf, "get_daily_data", side_effect=DataFetchError("no data")), patch.object(
        manager, "_filter_fetchers_by_capability", side_effect=lambda fs, **kw: fs
    ):
        with pytest.raises(DataFetchError):
            manager.get_daily_data("ABBN.SW")
    cn_provider.get_daily_data.assert_not_called()
    baostock.get_daily_data.assert_not_called()
    us_provider.get_daily_data.assert_not_called()

    with patch("src.config.get_config", return_value=SimpleNamespace(enable_chip_distribution=True)):
        assert manager.get_chip_distribution("ABBN.SW") is None
    akshare.get_chip_distribution.assert_not_called()

    with patch.object(manager, "_try_fetcher_quote", return_value=None) as fetch_quote:
        assert manager.get_realtime_quote("ABBN.SW") is None
    assert [call.args[1] for call in fetch_quote.call_args_list] == ["YfinanceFetcher"]

    with patch.object(yf, "get_stock_name", return_value="ABB Ltd"):
        assert manager.get_stock_name("ABBN.SW", allow_realtime=False) == "ABB Ltd"
    baostock.get_stock_name.assert_not_called()
    cn_provider.get_stock_name.assert_not_called()


def test_swiss_calendar_holidays_and_dst() -> None:
    import exchange_calendars

    cal = exchange_calendars.get_calendar("XSWX")
    assert tc.MARKET_EXCHANGE["ch"] == "XSWX"
    assert tc.MARKET_TIMEZONE["ch"] == "Europe/Zurich"
    for day, expected in (
        (date(2026, 1, 2), False),   # Berchtoldstag
        (date(2026, 1, 5), True),
        (date(2026, 5, 14), False),  # Ascension Day
        (date(2026, 12, 11), True),
        (date(2026, 12, 12), False),
    ):
        assert bool(cal.is_session(day)) is expected
        assert bool(tc.is_market_open("ch", day)) is expected

    winter = tc.get_market_now("ch", datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc))
    summer = tc.get_market_now("ch", datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc))
    assert winter.utcoffset() == timedelta(hours=1)
    assert summer.utcoffset() == timedelta(hours=2)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_swiss_prompt_preserves_chf_quote_and_usd_financial_currency(lang: str) -> None:
    from src.analyzer import GeminiAnalyzer
    from src.core.pipeline import StockAnalysisPipeline

    role = market_context.get_market_role("ABBN.SW", lang)
    guidance = market_context.get_market_guidelines("ABBN.SW", lang)
    assert "SIX" in role
    assert "CHF" in guidance
    assert "Europe/Zurich" in guidance

    pipeline = StockAnalysisPipeline.__new__(StockAnalysisPipeline)
    pipeline.config = SimpleNamespace(report_language=lang)
    pipeline.search_service = SimpleNamespace(news_window_days=7)
    quote = SimpleNamespace(name="ABB Ltd", price=71.12, currency="CHF", quote_type="EQUITY")
    fundamentals = {
        "earnings": {
            "data": {
                "financial_report": {"currency": "USD", "revenue": 32850000000},
                "dividend": {"currency": "CHF", "ttm_cash_dividend_per_share": 0.90},
            }
        }
    }
    context = pipeline._enhance_context(
        {"code": "ABBN.SW", "today": {"close": 71.12}},
        quote,
        None,
        None,
        fundamental_context=fundamentals,
    )
    analyzer = GeminiAnalyzer.__new__(GeminiAnalyzer)
    with patch.object(analyzer, "_get_skill_prompt_sections", return_value=("", "", True)):
        prompt = analyzer._format_prompt(context, quote.name, report_language=lang)
    currency_label = "Financial Statement Currency" if lang == "en" else "财报币种"
    assert f"| {currency_label} | USD |" in prompt
    assert "71.12 CHF" in prompt


def test_swiss_search_uses_foreign_english_path() -> None:
    from src.search_service import SearchService

    assert SearchService._is_foreign_stock("ABBN.SW") is True
    assert SearchService._is_foreign_stock("nesn.sw") is True


def test_swiss_decision_signal_portfolio_currency_and_cross_asset() -> None:
    assert PortfolioService._default_currency_for_market("ch") == "CHF"
    assert NotificationService._CURRENCY_SUFFIX["CHF"] == "瑞郎"
    assert "SSMI" in get_configured_symbol_table("ch", "indices")
    assert "USDCHF" in get_configured_symbol_table("ch", "fx")

    result = SimpleNamespace(
        success=True,
        code="ABBN.SW",
        name="ABB Ltd",
        sentiment_score=65,
        decision_type="buy",
        operation_advice="买入",
        confidence_level="中",
        report_language="zh",
        analysis_summary="ABB trend intact",
        buy_reason="Order momentum",
        key_points="Strong grid demand",
        dashboard={"core_conclusion": {"one_sentence": "Hold or accumulate"}},
    )
    payload = build_decision_signal_payload_from_report(
        result,
        trace_id="trace-abb",
        query_source="cli",
        report_type="full",
        profile_source="auto_default",
    )
    assert payload is not None
    assert payload["market"] == "ch"
    assert payload["stock_code"] == "ABBN.SW"

    cross_asset = CrossAssetContext(
        market="ch",
        trade_date="2026-12-11",
        risk_appetite="risk_on",
        impact_summary="Swiss SMI steady",
    )
    zh_section = format_cross_asset_context_prompt_section(cross_asset, report_language="zh")
    en_section = format_cross_asset_context_prompt_section(cross_asset, report_language="en")
    assert "（瑞士股）" in zh_section
    assert "(Swiss SIX)" in en_section
