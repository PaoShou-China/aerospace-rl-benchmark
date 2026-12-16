"""Full-scale reusable booster landing (v1 only).

The policy observes 30 values and commands seven normalized channels.
A successful episode includes two seconds of sampled stable pad contact.
Report terminal stability separately. See docs/landing-validation.md.
"""

from .env import RocketLandingEnv as RocketLandingEnv
