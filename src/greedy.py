from fractions import Fraction

def greedy(instance, free, items, guard):
    guard.check()
    remaining=instance.budget
    mask=free
    for item in sorted(items,key=lambda i:(-Fraction(i.numerator,i.denominator),-i.profit,i.sku)):
        if item.cost<=remaining:
            mask |= item.bit
            remaining-=item.cost
    return mask,{}
