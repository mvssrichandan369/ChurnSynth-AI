"""Offline fallback text: ticket messages and cancellation feedback from templates.

Templates are keyed by product family -> (category, sentiment) so the text always matches
both the product (box / streaming / SaaS) and the numeric sentiment score assigned by the
simulator.  Slots: {product} {order} {days} {day}.
"""
from __future__ import annotations

import numpy as np

# Simulator ticket-category *slots* (fixed order; the engine works on indices) and the
# label each slot gets per product family.
CATEGORY_SLOTS = {
    "box":       ["late_delivery", "billing", "quality_issue", "missing_item",
                  "app_issue", "plan_change", "cancellation_request", "general_inquiry"],
    "streaming": ["playback_issue", "billing", "content_quality", "missing_content",
                  "app_issue", "plan_change", "cancellation_request", "general_inquiry"],
    "saas":      ["downtime_outage", "billing", "bug_report", "missing_feature",
                  "integration_issue", "plan_change", "cancellation_request", "general_inquiry"],
}
# Churn-reason slot labels per family (slots: see simulator.lifecycle.REASONS)
REASON_LABELS = {
    "box":       ["price", "late_deliveries", "repeated_skips", "payment_failure", "poor_support",
                  "low_engagement", "seasonal_other", "competitor_switch", "feature_removed"],
    "streaming": ["price", "playback_quality", "low_usage", "payment_failure", "poor_support",
                  "content_library", "seasonal_other", "competitor_switch", "feature_removed"],
    "saas":      ["price", "reliability_issues", "low_usage", "payment_failure", "poor_support",
                  "low_engagement", "seasonal_other", "competitor_switch", "feature_removed"],
}

TICKET_TEMPLATES_BY_FAMILY: dict[str, dict[str, dict[str, list[str]]]] = {}

# --------------------------------------------------------------------------- shared
_BILLING = {
    "negative": [
        "I was charged twice for order #{order} and my card was declined on the retry. Please fix this immediately.",
        "Payment failed again even though my card is fine. This is really annoying.",
        "I cancelled last month but was still charged for {product}. I want a refund immediately.",
        "Why was I billed an extra amount this month? My plan hasn't changed.",
    ],
    "neutral": [
        "Could you explain the latest charge on my account for {product}?",
        "My payment did not go through. How can I update my card details?",
        "Can I switch to annual billing for {product}? Is it cheaper?",
    ],
    "positive": [
        "Thanks for sorting out my billing issue so fast, much appreciated!",
        "Got the refund - appreciate the quick resolution!",
    ],
}
_CANCEL_REQ_NEG_GENERIC = [
    "I want to cancel. I am not getting value from {product} any more.",
]
_CANCEL_NEUTRAL = [
    "What is the process to cancel my subscription and when is the last charge?",
    "Can I get a pro-rated refund if I cancel mid-month on {product}?",
]

# --------------------------------------------------------------------------- box
TICKET_TEMPLATES_BY_FAMILY["box"] = {
    "late_delivery": {
        "negative": [
            "My {product} order #{order} arrived {days} days late and everything was warm. This is the second time. Not acceptable.",
            "Where is my box? Tracking has not moved for {days} days. I am really frustrated.",
            "Delivery was late AGAIN. I plan my week around this {product}. Fix this or I am cancelling.",
        ],
        "neutral": [
            "Hi, order #{order} has not arrived yet. Can you tell me the expected delivery date?",
            "My {product} is a couple of days behind schedule. Could you check the status?",
        ],
        "positive": [
            "Thanks for the quick update on order #{order}. The box arrived a day late but support was great.",
        ],
    },
    "billing": _BILLING,
    "quality_issue": {
        "negative": [
            "Several items in my {product} were damaged or past their best. For this price I expected better.",
            "The quality has dropped noticeably over the last {days} boxes. Very disappointed.",
        ],
        "neutral": [
            "One item in order #{order} looked a bit bruised. Is that normal for the {product}?",
        ],
        "positive": [
            "Just wanted to say the last {product} was fantastic, though one item was slightly damaged. Could I get a credit?",
        ],
    },
    "missing_item": {
        "negative": [
            "Order #{order} was missing {days} items listed on the packing slip. This keeps happening.",
            "Half my {product} was not in the box. I want a refund.",
        ],
        "neutral": ["An item seems to be missing from order #{order}. Can you check?"],
        "positive": ["Thanks for the quick replacement of the missing item, great service."],
    },
    "app_issue": {
        "negative": [
            "The app crashes every time I try to customise my {product}. Useless.",
            "I cannot log in and the reset email never arrives. Very frustrating.",
        ],
        "neutral": [
            "How do I change my delivery day in the app?",
            "The app shows the wrong box contents for next week, is that a bug?",
        ],
        "positive": ["Love the new app update! Customising my box is so much easier now."],
    },
    "plan_change": {
        "negative": [
            "I tried to switch my plan three times and the app keeps rejecting it. Please do it manually.",
            "You removed the plan I was on without warning. The new one costs more per month.",
        ],
        "neutral": [
            "I would like to move from my current plan to a different one. What are the options?",
            "Can I pause my {product} for a few weeks?",
        ],
        "positive": ["Thanks! I would like to upgrade my plan because I am enjoying the {product} so much."],
    },
    "cancellation_request": {
        "negative": [
            "Please cancel my subscription. Deliveries keep being late and the price is too high.",
        ] + _CANCEL_REQ_NEG_GENERIC,
        "neutral": _CANCEL_NEUTRAL,
        "positive": ["I am pausing for a while, nothing wrong, I just have too many boxes piled up. Thanks!"],
    },
    "general_inquiry": {
        "negative": [
            "Nobody replied to my last question about the {product}. Is anyone there?",
            "I've been waiting {days} days for a response from support. This is unacceptable.",
        ],
        "neutral": [
            "Do you have any new flavours coming for the {product}?",
            "Is there a referral programme for the {product}?",
        ],
        "positive": ["Just a quick question: can I gift a {product} to a friend? Love the service!"],
    },
}

# --------------------------------------------------------------------------- streaming
TICKET_TEMPLATES_BY_FAMILY["streaming"] = {
    "playback_issue": {
        "negative": [
            "{product} keeps buffering even on fast Wi-Fi. This has been going on for {days} days.",
            "The stream drops to SD even though I pay for HD. Unacceptable.",
            "Playback freezes every evening around {day} prime time. Fix this or I am cancelling.",
        ],
        "neutral": [
            "The video keeps stuttering on my TV today. Is there an outage?",
            "Is {product} having playback problems right now? Nothing loads for me.",
        ],
        "positive": ["Thanks for fixing the buffering so quickly. Streams are smooth again."],
    },
    "billing": _BILLING,
    "content_quality": {
        "negative": [
            "Half the library on {product} is older than {days} years. It feels stale.",
            "The audio is out of sync on several titles. For this price I expected better.",
        ],
        "neutral": ["The picture quality on {product} seems lower than usual today. Is there an issue?"],
        "positive": ["Loving the new content update on {product}. Keep it coming!"],
    },
    "missing_content": {
        "negative": [
            "Several titles on my watchlist have disappeared from {product} without notice.",
            "You removed the shows I came here for. There is nothing left to watch.",
        ],
        "neutral": ["Some shows I was watching seem to have been removed. Can you confirm?"],
        "positive": ["Thanks for adding the missing season so quickly. Great service."],
    },
    "app_issue": {
        "negative": [
            "The {product} app won't load on my TV. I've reinstalled it {days} times already.",
            "Downloads keep failing halfway through. I can't watch offline at all.",
            "I cannot log in and the reset email never arrives. Very frustrating.",
        ],
        "neutral": [
            "Is there a way to download content for offline use on {product}?",
            "The app doesn't support picture-in-picture. Is that coming?",
        ],
        "positive": ["The new {product} interface is so much cleaner. Great work!"],
    },
    "plan_change": {
        "negative": [
            "I can't find the option to downgrade my {product} plan anywhere.",
            "You removed the plan I was on without warning and the replacement costs more.",
        ],
        "neutral": [
            "How many screens does the {product} standard plan support?",
            "I want to add another profile to my account. How do I do that?",
        ],
        "positive": ["Just upgraded to the premium tier. Loving the extra features already!"],
    },
    "cancellation_request": {
        "negative": [
            "Cancel my account please. The content library hasn't been updated in {days} months.",
            "I want to cancel. A competitor offers more for less.",
        ] + _CANCEL_REQ_NEG_GENERIC,
        "neutral": _CANCEL_NEUTRAL,
        "positive": ["Taking a break from {product} but will definitely be back once the new season drops!"],
    },
    "general_inquiry": {
        "negative": [
            "I've been waiting {days} days for a response from {product} support. This is unacceptable.",
            "Nobody replied to my last question. Is anyone there?",
        ],
        "neutral": [
            "Does {product} offer a student or family discount?",
            "Can I share my account with someone in a different city?",
            "Will {product} add more documentaries soon? That's what I subscribe for.",
        ],
        "positive": ["Really happy with {product} overall. Just wondering if you plan to add 4K streaming?"],
    },
}

# --------------------------------------------------------------------------- SaaS
TICKET_TEMPLATES_BY_FAMILY["saas"] = {
    "downtime_outage": {
        "negative": [
            "{product} has been down for {days} hours and our whole team is blocked. This is the second outage this month.",
            "Your status page says all good but nobody on my team can log in. Fix this or we are leaving.",
            "Another outage during our busy hours. We cannot rely on {product} like this.",
        ],
        "neutral": [
            "Is there an incident right now? Pages are loading very slowly.",
            "Could you share the root cause of yesterday's downtime?",
        ],
        "positive": ["Thanks for the fast incident updates yesterday. Appreciate the transparency."],
    },
    "billing": _BILLING,
    "bug_report": {
        "negative": [
            "Exports from {product} have been failing for {days} days and lose data. Please prioritise.",
            "A recent update broke our saved reports. This is a serious regression.",
        ],
        "neutral": [
            "I think I found a bug: filters reset after refresh. Can you confirm?",
            "The dashboard shows different totals than the CSV export. Is that expected?",
        ],
        "positive": ["Thanks for patching the bug so quickly. The fix works well."],
    },
    "missing_feature": {
        "negative": [
            "You removed a feature we relied on without any warning. That is why we subscribed.",
            "The plan page lists features that do not actually work in {product}.",
        ],
        "neutral": [
            "Is single sign-on on the roadmap for {product}?",
            "Can we get role-based permissions on our current plan?",
        ],
        "positive": ["The new feature release is exactly what our team asked for. Thank you!"],
    },
    "integration_issue": {
        "negative": [
            "The integration with our CRM has been failing for {days} days. Our data is out of sync.",
            "API calls keep returning errors since the last update. Our automation is broken.",
        ],
        "neutral": [
            "How do I connect {product} to our Slack workspace?",
            "Does the API support webhooks for new records?",
        ],
        "positive": ["The new integration was easy to set up. Great work!"],
    },
    "plan_change": {
        "negative": [
            "I can't find how to downgrade our {product} plan. Please do it for us.",
            "The new pricing tier removed seats we were using. The replacement costs more.",
        ],
        "neutral": [
            "We want to add {days} more seats. What is the cost per seat?",
            "Can we move from monthly to annual billing and keep our current plan?",
        ],
        "positive": ["We are upgrading our plan because our team loves {product}. Thanks!"],
    },
    "cancellation_request": {
        "negative": [
            "Please cancel our subscription. The tool is not giving our team enough ROI.",
            "We are cancelling because a competitor offers more for less.",
        ] + _CANCEL_REQ_NEG_GENERIC,
        "neutral": _CANCEL_NEUTRAL,
        "positive": ["We are pausing {product} for now while we restructure. We will be back!"],
    },
    "general_inquiry": {
        "negative": [
            "I've been waiting {days} days for a response from {product} support. This is unacceptable.",
            "Nobody answered our onboarding question. Is anyone there?",
        ],
        "neutral": [
            "Do you offer discounts for non-profits or startups?",
            "Is there a data-processing agreement we can sign?",
        ],
        "positive": ["Quick question: can we add a teammate for a trial? We love {product}!"],
    },
}

# Backwards-compatible alias (box templates)
TICKET_TEMPLATES = TICKET_TEMPLATES_BY_FAMILY["box"]

CANCEL_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "price": {
        "negative": [
            "The price increase is too much for what I get. Cancelling.",
            "Not worth the money anymore. Other services are cheaper.",
            "You raised the price by {days} dollars with zero notice. I'm out.",
            "The annual price hike was the final straw. Switching to a competitor.",
        ],
        "neutral":  [
            "Budget is tight right now so I need to cut subscriptions.",
            "Trimming my monthly expenses — {product} didn't make the cut this time.",
        ],
    },
    "late_deliveries": {
        "negative": [
            "Too many late deliveries. I cannot rely on this service.",
            "Boxes kept arriving late and I stopped trusting the delivery.",
            "Third late delivery in a row. Done with this.",
        ],
        "neutral":  [
            "Delivery timing no longer works for my schedule.",
        ],
    },
    "repeated_skips": {
        "negative": [
            "I keep skipping boxes because I have too much stock. Not useful anymore.",
            "I've skipped the last {days} months. Easier to just cancel.",
        ],
        "neutral":  [
            "I was skipping most weeks so it made sense to stop.",
            "Not using the service enough to justify the cost.",
        ],
    },
    "payment_failure": {
        "negative": [
            "My payment kept failing and nobody helped me fix it.",
            "Had {days} failed charges in a row. The whole experience was a mess.",
        ],
        "neutral":  [
            "Subscription ended after repeated payment problems on my card.",
        ],
    },
    "poor_support": {
        "negative": [
            "Support took days to reply and never solved my issue.",
            "Terrible customer service experience, so I am leaving.",
            "Reached out to support {days} times and my issue was never resolved.",
        ],
        "neutral":  [
            "Unresolved support issues led me to cancel.",
        ],
    },
    "low_engagement": {
        "negative": [
            "I lost interest and stopped using {product}. Pointless to keep paying.",
            "Haven't used the service in {days} weeks. Not worth the money anymore.",
            "It stopped feeling useful to me, so I am cancelling.",
        ],
        "neutral":  [
            "I am not using it enough anymore. Might come back later.",
            "Taking a break for now. I may return when I need it again.",
        ],
    },
    "content_library": {
        "negative": [
            "The content library has shrunk massively in the last {days} months. Not worth it.",
            "You removed all the shows I actually watched. There's nothing left for me.",
            "The original content is not good enough to justify the price anymore.",
            "Competitors have better exclusive content right now. Making the switch.",
        ],
        "neutral":  [
            "I've finished everything I wanted to watch. Will re-subscribe when new seasons drop.",
            "Nothing in the new releases interests me right now.",
        ],
    },
    "competitor_switch": {
        "negative": [
            "Switching to a competitor — they offer more for less.",
            "A rival service launched with features I've been asking for years. Goodbye.",
            "The new service in town is simply better value. I'm moving on.",
        ],
        "neutral":  [
            "Trying out a competitor for a while. May come back.",
            "Consolidating my subscriptions and going with another provider.",
        ],
    },
    "feature_removed": {
        "negative": [
            "You removed the feature I used most without any warning. That's why I subscribed.",
            "Removing features from my plan without a price reduction is unacceptable.",
            "The plan I was on was discontinued and the replacement costs more. No thanks.",
        ],
        "neutral":  [
            "The feature I relied on was removed in the latest update. Not useful anymore.",
        ],
    },
    "seasonal_other": {
        "negative": [
            "Moving house and cannot keep the subscription.",
        ],
        "neutral":  [
            "Cutting back after the holidays, nothing wrong with the service.",
            "Taking a break for personal reasons. Might be back.",
        ],
    },
}

CANCEL_TEMPLATES.update({
    "playback_quality": {
        "negative": [
            "Constant buffering and drops to low quality. I cannot enjoy anything on {product}.",
            "Streams kept freezing for {days} weeks. Not what I am paying for.",
            "The picture and sound quality got worse and support did nothing about it.",
        ],
        "neutral": [
            "Playback problems made it not worth keeping the subscription.",
        ],
    },
    "low_usage": {
        "negative": [
            "I barely open {product} anymore. Paying for something I do not use.",
            "Haven't used it in {days} weeks, so I am cancelling.",
        ],
        "neutral": [
            "Not using it enough to justify the cost.",
            "I only used {product} a few times, so I am stopping for now.",
        ],
    },
    "reliability_issues": {
        "negative": [
            "Too many outages. We cannot run our work on {product} like this.",
            "Downtime happened {days} times this quarter. We are moving to another tool.",
            "Sync errors and slow performance kept breaking our workflow.",
        ],
        "neutral": [
            "Reliability has not been good enough for our team.",
        ],
    },
})


def _fill(text: str, rng: np.random.Generator, product: str) -> str:
    return text.format(product=product, order=int(rng.integers(100000, 999999)),
                       days=int(rng.integers(2, 7)), day=["Mon", "Tue", "Wed", "Thu", "Fri"][int(rng.integers(0, 5))])


_OPEN = ["", "", "Hi team, ", "Hello, ", "Hey, ", "Good morning, "]
_CLOSE = ["", "", " Thanks.", " Please advise.", " Looking forward to your reply.", " Cheers."]


def render_ticket(category: str, sentiment: str, rng: np.random.Generator, product: str = "box",
                  family: str = "box") -> str:
    fam = TICKET_TEMPLATES_BY_FAMILY.get(family, TICKET_TEMPLATES_BY_FAMILY["box"])
    pool = fam.get(category, fam["general_inquiry"])
    options = pool.get(sentiment) or pool.get("neutral") or ["Hello, I need some help."]
    body = _fill(str(rng.choice(options)), rng, product)
    return f"{rng.choice(_OPEN)}{body}{rng.choice(_CLOSE)}".strip()


def render_cancellation(reason: str, rng: np.random.Generator, product: str = "box") -> str:
    pool = CANCEL_TEMPLATES.get(reason, CANCEL_TEMPLATES["seasonal_other"])
    tone = "negative" if rng.random() < 0.7 else "neutral"
    options = pool.get(tone) or pool.get("neutral") or pool.get("negative")
    return _fill(str(rng.choice(options)), rng, product)
