from domain_service.db import seed_ns

if __name__ == '__main__':
    res = seed_ns('prod', reset_tickets=False)
    print('domain seed:', res)
