# Agent graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	forecast(forecast)
	alert(alert)
	drift(drift)
	retrain(retrain)
	report_gate(report_gate)
	report(report)
	__end__([<p>__end__</p>]):::last
	__start__ --> forecast;
	alert --> drift;
	drift -.-> report_gate;
	drift -.-> retrain;
	forecast --> alert;
	report_gate -.-> __end__;
	report_gate -.-> report;
	retrain --> report_gate;
	report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
