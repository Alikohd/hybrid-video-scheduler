import pytest

from hvs.link import MIN_SAMPLE_BYTES, RTT_WINDOW, LinkEstimate


def test_latency_is_minimum_of_recent_samples():
    link = LinkEstimate()
    for rtt in (0.040, 0.025, 0.090):
        link.add_rtt(rtt)
    assert link.latency_ms == pytest.approx(25)
    for _ in range(RTT_WINDOW):
        link.add_rtt(0.050)
    assert link.latency_ms == pytest.approx(50)  # старые замеры вытеснены


def test_bandwidth_is_smoothed():
    link = LinkEstimate(alpha=0.5)
    link.add_upload(10_000_000, 1.0)
    link.add_upload(10_000_000, 0.5)
    assert link.up_mbps == pytest.approx((80 + 160) / 2)


def test_bandwidth_excludes_latency_from_transfer_time():
    link = LinkEstimate()
    link.add_rtt(0.5)
    link.add_download(10_000_000, 1.5)  # 80 Мбит за 1 с без учёта задержки
    assert link.down_mbps == pytest.approx(80)
    assert link.up_mbps is None


def test_reset_forgets_previous_estimates():
    link = LinkEstimate()
    link.add_rtt(0.04)
    link.add_download(10_000_000, 1.0)
    link.reset()
    assert link.report() == {}


def test_small_transfers_do_not_change_bandwidth():
    link = LinkEstimate()
    link.add_upload(MIN_SAMPLE_BYTES - 1, 0.1)
    assert link.report() == {}
