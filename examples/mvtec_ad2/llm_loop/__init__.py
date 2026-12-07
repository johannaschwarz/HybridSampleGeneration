"""LLM-guided configuration loop for the hybrid generator on MVTec AD 2.

Each iteration generates synthetic variations of a fixed set of real anomalies
with one generator configuration, measures them (generator evaluation, IC-LPIPS and an
LLM image judge) and lets an LLM propose the next configuration as a small diff.
See README.md for the workflow and the commands.
"""
