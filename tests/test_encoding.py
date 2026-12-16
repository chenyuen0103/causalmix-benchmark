import unittest

from causalmix import encode, decode


class Encoding(unittest.TestCase):
    def test_mixed_and_repeated(self):
        row = [10, 1, 0, 1, -1.1234567890123457]
        other = [0, 0, 0, 0, 1.2e-17]
        packet = dict(nodes=list('abcde'), cardinalities=dict(a=11,b=2,c=2,d=2),
                      metadata=dict(states=dict.fromkeys('abcd',[])),
                      data=[row,other,row],interventions={'a':[row],'e':[]})
        for method in ('raw','packed','histogram','dictionary'):
            encoded = encode(packet,method)
            expected = packet
            if method=='histogram':
                self.assertEqual(encoded['data'][1][1],2)
                expected = dict(packet,data=[other,row,row])
            self.assertEqual(decode(encoded,method),expected)

    def test_zero_prefix(self):
        row = [0,0,1]
        p = dict(nodes=list('abc'),metadata=dict(states=dict.fromkeys('abc',[])),
                 cardinalities=dict.fromkeys('abc',2),data=[row],interventions={})
        self.assertEqual(encode(p,'packed')['data'],['001'])
        self.assertEqual(decode(encode(p,'dictionary'),'dictionary'),p)
