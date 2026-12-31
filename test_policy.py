import unittest
from route import decide,Router

class PolicyTests(unittest.TestCase):
    def test_early_exit(self):
        self.assertEqual(decide([.9,.1],None,None,[.9,.8]),(0,'XGBoost'))
    def test_second(self):
        self.assertEqual(decide([.6,.4],[.1,.9],None,[.9,.8]),(1,'BERT'))
    def test_agreement(self):
        self.assertEqual(decide([.6,.4],[.4,.6],1,[.9,.8]),(1,'LLM agreement'))
    def test_review(self):
        for v in [None,-1,2,8]:
            self.assertEqual(decide([.6,.4,0],[.4,.6,0],v,[.9,.8]),(-1,'Review'))
    def test_empty(self):
        self.assertEqual(Router.route(None,' ',[.9,.8])['stage'],'Review')
