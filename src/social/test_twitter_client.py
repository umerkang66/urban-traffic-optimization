"""Run from src/social with python -m unittest test_twitter_client."""

import unittest
from unittest.mock import Mock

from twitter_client import TwitterAPIError, TwitterClient


class ShutdownTests(unittest.TestCase):
    def setUp(self):
        self.client = TwitterClient(["first", "second"], max_retries=1)
        self.addCleanup(self.client.session.close)
        self.request = Mock()
        self.client.session.request = self.request
        self.gone = Mock(status_code=410, text="Gone")
        self.gone.json.return_value = {"code": "service_discontinued"}

    def test_search_does_not_penalize_keys(self):
        self.request.return_value = self.gone
        with self.assertRaisesRegex(TwitterAPIError, "shut down"):
            self.client.search_tweets("traffic")
        self.request.assert_called_once()
        for key in self.client.key_states:
            self.assertEqual(key.failure_count, 0)
            self.assertTrue(key.is_active)

    def test_stop_both_batch_readers_after_the_first_page(self):
        for read in (self.client.get_tweets_by_ids, self.client.get_tweets_by_ids_iter):
            with self.subTest(reader=read.__name__):
                self.request.reset_mock()
                page = Mock(status_code=200)
                page.json.return_value = {"tweets": [{"id": "1"}]}
                self.request.side_effect = [page] + [self.gone] * 4
                with self.assertRaisesRegex(TwitterAPIError, "shut down"):
                    list(read(["1", "2", "3"], batch_size=1))
                self.assertEqual(self.request.call_count, 2)

    def test_an_unrelated_gone_response_keeps_the_existing_fallback(self):
        self.gone.json.return_value = {"code": "other"}
        page = Mock(status_code=200)
        page.json.return_value = {"tweets": []}
        self.request.side_effect = [self.gone, page]
        self.assertEqual(self.client.search_tweets("traffic"), {"tweets": []})
        self.assertEqual(self.request.call_count, 2)
