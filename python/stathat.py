import urllib
import urllib2

class StatHat:

        def http_post(self, path, data):
                pdata = urllib.urlencode(data)
                # StatHat's API is offline; EzStat accepts the same /c, /v and /ez calls.
                # Python-urllib's default User-Agent is blocked at the edge, so name the client.
                req = urllib2.Request('https://api.ezstat.dev' + path, pdata,
                                      {'User-Agent': 'codesnip-stathat/1.0'})
                resp = urllib2.urlopen(req)
                return resp.read()

        def post_value(self, user_key, stat_key, value):
                return self.http_post('/v', {'key': stat_key, 'ukey': user_key, 'value': value})

        def post_count(self, user_key, stat_key, count):
                return self.http_post('/c', {'key': stat_key, 'ukey': user_key, 'count': count})

        def ez_post_value(self, email, stat_name, value):
                return self.http_post('/ez', {'email': email, 'stat': stat_name, 'value': value})

        def ez_post_count(self, email, stat_name, count):
                return self.http_post('/ez', {'email': email, 'stat': stat_name, 'count': count})

