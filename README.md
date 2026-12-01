# Gaia DR4 Wobble Sieve

A release-week filter that hunts for unseen giant planets and brown dwarfs around **white dwarfs within 50 pc**
in Gaia DR4 epoch astrometry. Part of OPERATION ZEUS (mission 5), Taj Sarin, Tempus Innovation Corp.

How it works, in plain words: Gaia measures each star's position many times over 5.5 years. A star with an
unseen companion wobbles in a small ellipse. The sieve fits each white dwarf with a "lonely star" model, then
searches every orbital period from 20 days to 11 years for a better fit, and then tries hard to kill each signal:

- **Scanning-law aliases:** periods at 62.97 d (Gaia's spin-axis precession), half a year, one year, or the
  ~54-day feature seen in the DR4 pre-release data (arXiv:2611.08282).
- **Scan-angle test:** a signal that depends only on Gaia's scan direction is a blended neighbour or a systematic, not an orbit.
- **Split-half test:** the orbit must look the same in both halves of the data.
- **Twin test:** when the white dwarf has a wide-binary partner star, Gaia scans both in the same pass. A real
  planet moves only the white dwarf; a spacecraft or calibration glitch moves both.

## Files
- `tools/fetch.py`: downloads ESA's DR4 pre-release sample, the 50 pc white-dwarf list (Gentile Fusillo et al. 2021),
  wide-binary partners (El-Badry et al. 2021) and Gaia DR3 quality columns, then DR4 epoch astrometry once the archive serves it.
- `tools/run_sieve.py`: runs the sieve and writes `results/prerelease_check.csv` and `results/candidates.csv`.
- `sieve/`: the model (`core.py`), the twin test (`twin.py`) and injection-recovery tests (`inject.py`).
- `.github/workflows/fetch.yml`: runs both on GitHub every 2 hours from 2 to 6 December 2026, and on demand.
- `PLAN.md`: question, kill criteria, method proof so far, prior work and release-day plan.

## Status
Trust level T1. Tested on ESA's real DR4-format test data (5-parameter fits match ESA's to 0.0003 mas in parallax)
and by injection-recovery (see `PLAN.md`). Nothing here is a discovery claim.

Run locally: `pip install numpy pandas pyarrow scipy astropy astroquery gaiasupdate`, then
`python tools/fetch.py` and `python tools/run_sieve.py`.

Built with help from Claude (Anthropic). MIT licence.
