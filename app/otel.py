import os
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from app.cfg import env

_init_done = False
_mem_exp: InMemorySpanExporter | None = None


def setup_otel() -> trace.Tracer:
    global _init_done, _mem_exp
    if _init_done:
        return trace.get_tracer('nimbus.agent')
    res = Resource.create({'service.name': 'nimbus-agent', 'openinference.project.name': 'nimbus-support'})
    prov = TracerProvider(resource=res)
    # в тестах пишем спаны в память, в обычной работе шлем в phoenix по otlp
    if env.llm_mode == 'mock' or os.environ.get('PYTEST_CURRENT_TEST'):
        _mem_exp = InMemorySpanExporter()
        prov.add_span_processor(SimpleSpanProcessor(_mem_exp))
    else:
        exp = OTLPSpanExporter(endpoint=env.otel_endpoint)
        prov.add_span_processor(BatchSpanProcessor(exp))
    trace.set_tracer_provider(prov)
    _init_done = True
    return trace.get_tracer('nimbus.agent')


def get_tracer() -> trace.Tracer:
    return setup_otel()


def get_mem_spans() -> list:
    if _mem_exp is None:
        return []
    return list(_mem_exp.get_finished_spans())
