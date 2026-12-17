import asyncio
import sys
from app.rag import index_knowledge


async def _run():
    force = '--force' in sys.argv
    res = await index_knowledge(force=force)
    print('app seed:', res)


if __name__ == '__main__':
    asyncio.run(_run())
