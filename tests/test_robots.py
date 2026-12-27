"""robots.txt with the wildcards that ``urllib.robotparser`` reads as letters."""

from __future__ import annotations

from src.parser.robots import Robots

KLEINANZEIGEN = """
User-agent: Googlebot
Disallow: /nogoogle

User-agent: *
Disallow: /*/anbieter:*
Disallow: /*/c*r1
Disallow: /*/seite:6*
Disallow: /s-feed.rss
"""


def test_a_wildcard_in_the_middle_of_a_rule():
    robots = Robots.parse(KLEINANZEIGEN, "CarsbuyerBot")
    assert robots.allows("/s-autos/volkswagen/c216+autos.marke_s:volkswagen")
    assert not robots.allows("/s-autos/anbieter:privat/c216")
    assert not robots.allows("/s-autos/seite:6/c216")
    assert robots.allows("/s-autos/seite:5/c216")


def test_a_rule_written_for_searches_closes_an_advert_it_happens_to_match():
    robots = Robots.parse(KLEINANZEIGEN, "CarsbuyerBot")
    assert not robots.allows("/s-anzeige/clio-r17-alu/3601234567-216-1")
    assert robots.allows("/s-anzeige/vw-polo/3601234567-216-1")


def test_the_group_that_names_us_replaces_the_one_for_everybody():
    text = "User-agent: *\nDisallow: /\n\nUser-agent: CarsbuyerBot\nDisallow: /private\n"
    robots = Robots.parse(text, "CarsbuyerBot")
    assert robots.allows("/cars") and not robots.allows("/private/1")
    assert not Robots.parse(text, "SomebodyElse").allows("/cars")


def test_the_longest_rule_wins_and_a_tie_allows():
    robots = Robots.parse("User-agent: *\nDisallow: /a\nAllow: /a/cars\nDisallow: /b\nAllow: /b",
                          "x")
    assert robots.allows("/a/cars/1") and not robots.allows("/a/other")
    assert robots.allows("/b")


def test_a_dollar_ends_the_path_and_a_comment_is_not_a_rule():
    robots = Robots.parse("User-agent: *\nDisallow: /*.pdf$ # files\nDisallow:\n", "x")
    assert not robots.allows("/a.pdf") and robots.allows("/a.pdf?page=2")


def test_two_agents_can_share_one_group():
    robots = Robots.parse("User-agent: A\nUser-agent: B\nDisallow: /x\n\nUser-agent: C\n"
                          "Disallow: /y", "b")
    assert not robots.allows("/x") and robots.allows("/y")


def test_no_rules_leave_everything_open():
    assert Robots().allows("/anything") and Robots.parse("", "x").allows("/anything")
