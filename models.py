import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Tuple, List, Dict

class ConvE(nn.Module):
    def __init__(self, emb_dim, reshape, kernel_size, out_channel):
        super(ConvE, self).__init__()
        self.emb_dim = emb_dim
        self.input_drop = torch.nn.Dropout(0.2)
        self.feature_map_drop = torch.nn.Dropout2d(0.2)
        self.hidden_drop = torch.nn.Dropout(0.3)
        self.conv_out_channels = out_channel
        self.reshape = reshape
        self.kernel_size = kernel_size
        self.stride = 1
        # convolution layer, in_channels=1, out_channels=32, kernel_size=(3, 3), stride=1, padding=0
        self.conv1 = torch.nn.Conv2d(1, self.conv_out_channels, self.kernel_size, 1, 0, bias=True)
        self.bn0 = torch.nn.BatchNorm2d(1)  # batch normalization over a 4D input
        self.bn1 = torch.nn.BatchNorm2d(self.conv_out_channels)
        self.bn2 = torch.nn.BatchNorm1d(self.emb_dim)
        filtered_h = (self.reshape[0] * 2 - self.kernel_size[0]) // self.stride + 1
        filtered_w = (self.reshape[1] - self.kernel_size[1]) // self.stride + 1
        fc_length = self.conv_out_channels * filtered_h * filtered_w
        self.fc = torch.nn.Linear(fc_length, self.emb_dim)

    def forward(self, s, r):
        batch_size = s.size(0)
        e1 = s.view(-1, 1, *self.reshape)
        r = r.view(-1, 1, *self.reshape)
        stacked_inputs = torch.cat([e1, r], 2)  # (batch_size, 1, 2*emb_dim1, emb_dim2)

        stacked_inputs = self.bn0(stacked_inputs)
        x = self.input_drop(stacked_inputs)
        x = self.conv1(x)  # (batch_size, conv_out_channels, 2*emb_dim1-2, emb_dim2-2)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)  # (batch_size, hidden_size)
        x = self.fc(x)  # (batch_size, embedding_dim)
        x = self.hidden_drop(x)
        x = self.bn2(x)
        return x

class ConvR():
    def __init__(self,  emb_dim, reshape, kernel_size, out_channel, dev='cpu'):
        super(ConvR, self).__init__()
        # self.entity_cnt = config.get('entity_cnt')
        # self.relation_cnt = config.get('relation_cnt')
        # kwargs = config.get('model_hyper_params')
        self.conv_out_channels = out_channel
        self.reshape = reshape
        self.kernel_size = kernel_size
        self.stride = 1
        self.emb_dim = emb_dim
        # self.emb_dim = {
        #     'entity': kwargs.get('emb_dim'),
        #     'relation': self.conv_out_channels * self.kernel_size[0] * self.kernel_size[1]
        # }
        self.input_drop = torch.nn.Dropout(0.2)
        self.feature_map_drop = torch.nn.Dropout2d(0.2)
        self.hidden_drop = torch.nn.Dropout(0.3)
        self.bn0 = torch.nn.BatchNorm2d(1).to(dev)  # batch normalization over a 4D input
        self.bn1 = torch.nn.BatchNorm2d(self.conv_out_channels).to(dev)
        self.bn2 = torch.nn.BatchNorm1d(self.emb_dim).to(dev)
        self.bn3 = torch.nn.BatchNorm1d(self.emb_dim).to(dev)

        self.filtered = [(self.reshape[0] - self.kernel_size[0]) // self.stride + 1,
                         (self.reshape[1] - self.kernel_size[1]) // self.stride + 1]
        fc_length = self.filtered[0] * self.filtered[1]
        self.ker_fc = torch.nn.Linear(emb_dim, out_channel * kernel_size[0] * kernel_size[1]).to(dev)
        self.fc = torch.nn.Linear(fc_length * self.conv_out_channels, self.emb_dim).to(dev)

    def forward(self, s, r):
        batch_size = s.size(0)

        s = s.view(-1, 1, *self.reshape)
        # s = self.bn0(s).view(1, -1, *self.reshape)
        s = s.view(1, -1, *self.reshape)
        e1 = self.input_drop(s)

        # r = self.bn2(r)
        r = self.input_drop(r)
        r_kernels = self.ker_fc(r)
        r_kernels = r_kernels.view(batch_size, self.conv_out_channels, *self.kernel_size)

        x = F.conv2d(e1, r_kernels, groups=batch_size, padding=0, stride=self.stride)
        x = x.view(batch_size, self.conv_out_channels, *self.filtered)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_drop(x)
        x = self.bn3(x)
        return x

class Attention(nn.Module):

    def __init__(
            self, d_embd, d_kv, drop1=0.2, drop2=0.3):
        super(Attention, self).__init__()
        self.d_kv = d_kv
        self.d_embd = d_embd
        self.w_q = nn.Linear(d_embd, self.d_kv * self.d_kv)
        self.w_k = nn.Linear(d_embd, self.d_kv * self.d_kv)
        self.w_v = nn.Linear(d_embd, self.d_kv * self.d_kv)

        self.fc = nn.Linear(self.d_kv * self.d_kv, self.d_embd)
        nn.init.xavier_normal_(self.fc.weight)
        self.fc_dropout = nn.Dropout(drop2)

        self.temperature = np.power(self.d_kv, 0.5)
        self.softmax = nn.Softmax(dim=2)
        self.dropout = nn.Dropout(drop1)

        self.bn = nn.LayerNorm(self.d_embd)

    def forward(self, h, r):
        #
        q = self.w_q(r).view(-1, self.d_kv, self.d_kv)
        k = self.w_k(h).view(-1, self.d_kv, self.d_kv)
        v = self.w_k(h).view(-1, self.d_kv, self.d_kv)
        #
        attn = torch.bmm(q, k.transpose(1, 2))
        attn = attn / self.temperature
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        output = torch.bmm(attn, v)
        #
        output = output.view(output.size(0), -1)
        output = self.fc(output)
        output = self.fc_dropout(output)
        output = self.bn(output)
        return output

class TKBCModel(nn.Module, ABC):
    @abstractmethod
    def get_rhs(self, chunk_begin: int, chunk_size: int):
        pass

    @abstractmethod
    def get_queries(self, queries: torch.Tensor):
        pass

    @abstractmethod
    def score(self, x: torch.Tensor):
        pass

    @abstractmethod
    def forward_over_time(self, x: torch.Tensor):
        pass

    def get_ranking(
            self, queries: torch.Tensor,
            filters: Dict[Tuple[int, int, int], List[int]],
            batch_size: int = 1000, chunk_size: int = -1
    ):
        """
        Returns filtered ranking for each queries.
        :param queries: a torch.LongTensor of quadruples (lhs, rel, rhs, timestamp)
        :param filters: filters[(lhs, rel, ts)] gives the elements to filter from ranking
        :param batch_size: maximum number of queries processed at once
        :param chunk_size: maximum number of candidates processed at once
        :return:
        """
        # import ipdb
        # ipdb.set_trace()
        if chunk_size < 0:
            chunk_size = self.sizes[2]
        ranks = torch.ones(len(queries))
        with torch.no_grad():
            c_begin = 0
            while c_begin < self.sizes[2]:
                b_begin = 0
                rhs = self.get_rhs(c_begin, chunk_size)
                while b_begin < len(queries):
                    
                    these_queries = queries[b_begin:b_begin + batch_size]
                    q, tmp = self.get_queries(these_queries)
                    scores = q[0]@rhs + torch.sum(q[1]*tmp, dim=1).unsqueeze(1)
                    targets = self.score(these_queries)
                    assert not torch.any(torch.isinf(scores)), "inf scores"
                    assert not torch.any(torch.isnan(scores)), "nan scores"
                    assert not torch.any(torch.isinf(targets)), "inf targets"
                    assert not torch.any(torch.isnan(targets)), "nan targets"
                    # set filtered and true scores to -1e6 to be ignored
                    # take care that scores are chunked
                    for i, query in enumerate(these_queries):
                        filter_out = filters[(query[0].item(), query[1].item(), query[3].item())]
                        filter_out += [queries[b_begin + i, 2].item()]
                        if chunk_size < self.sizes[2]:
                            filter_in_chunk = [
                                int(x - c_begin) for x in filter_out
                                if c_begin <= x < c_begin + chunk_size
                            ]
                            scores[i, torch.LongTensor(filter_in_chunk)] = -1e6
                        else:
                            scores[i, torch.LongTensor(filter_out)] = -1e6
                    ranks[b_begin:b_begin + batch_size] += torch.sum(
                        (scores >= targets).float(), dim=1
                    ).cpu()

                    b_begin += batch_size

                c_begin += chunk_size
        return ranks

    def get_auc(
            self, queries: torch.Tensor, batch_size: int = 1000
    ):
        """
        Returns filtered ranking for each queries.
        :param queries: a torch.LongTensor of quadruples (lhs, rel, rhs, begin, end)
        :param batch_size: maximum number of queries processed at once
        :return:
        """
        all_scores, all_truth = [], []
        all_ts_ids = None
        with torch.no_grad():
            b_begin = 0
            while b_begin < len(queries):
                these_queries = queries[b_begin:b_begin + batch_size]
                scores = self.forward_over_time(these_queries)
                all_scores.append(scores.cpu().numpy())
                if all_ts_ids is None:
                    all_ts_ids = torch.arange(0, scores.shape[1]).to(self.dev)[None, :]
                assert not torch.any(torch.isinf(scores) + torch.isnan(scores)), "inf or nan scores"
                truth = (all_ts_ids <= these_queries[:, 4][:, None]) * (all_ts_ids >= these_queries[:, 3][:, None])
                all_truth.append(truth.cpu().numpy())
                b_begin += batch_size

        return np.concatenate(all_truth), np.concatenate(all_scores)

    def get_time_ranking(
            self, queries: torch.Tensor, filters: List[List[int]], chunk_size: int = -1
    ):
        """
        Returns filtered ranking for a batch of queries ordered by timestamp.
        :param queries: a torch.LongTensor of quadruples (lhs, rel, rhs, timestamp)
        :param filters: ordered filters
        :param chunk_size: maximum number of candidates processed at once
        :return:
        """
        if chunk_size < 0:
            chunk_size = self.sizes[2]
        ranks = torch.ones(len(queries))
        with torch.no_grad():
            # ipdb.set_trace()
            c_begin = 0
            q = self.get_queries(queries)
            targets = self.score(queries)
            while c_begin < self.sizes[2]:
                rhs = self.get_rhs(c_begin, chunk_size)
                scores = q @ rhs
                # scores = q
                # set filtered and true scores to -1e6 to be ignored
                # take care that scores are chunked
                for i, (query, filter) in enumerate(zip(queries, filters)):
                    filter_out = filter + [query[2].item()]
                    if chunk_size < self.sizes[2]:
                        filter_in_chunk = [
                            int(x - c_begin) for x in filter_out
                            if c_begin <= x < c_begin + chunk_size
                        ]
                        max_to_filter = max(filter_in_chunk + [-1])
                        assert max_to_filter < scores.shape[1], f"fuck {scores.shape[1]} {max_to_filter}"
                        scores[i, filter_in_chunk] = -1e6
                    else:
                        scores[i, filter_out] = -1e6
                ranks += torch.sum(
                    (scores >= targets).float(), dim=1
                ).cpu()

                c_begin += chunk_size
        return ranks

class TeriRot(TKBCModel):
    def __init__(
            self, model: str, sizes: Tuple[int, int, int, int], rank: int,
            reshape: Tuple[int, int], kernel_size: Tuple[int, int], out_channel: int, cycle=365, dev='cpu'
    ):
        super(TeriRot, self).__init__()
        self.cycle = cycle
        self.sizes = sizes
        self.rank = rank
        self.pi = 3.14159265358979323846
        self.linear = nn.Linear(rank, rank//2)
        self.sig = nn.Sigmoid()
        self.embeddings = nn.ModuleList([
            nn.Embedding(sizes[0], 2*rank, sparse=True),
            nn.Embedding(sizes[1], 2*rank, sparse=True),
            nn.Embedding(sizes[0], 2*rank, sparse=True),
            nn.Embedding(sizes[3] + 1, 2*rank, sparse=True),
            nn.Embedding(sizes[3] + 1, 2*rank, sparse=True),
            nn.Embedding(sizes[3] + 1, 2*rank, sparse=True),
            nn.Embedding(sizes[3]//self.cycle + 1, 2*rank, sparse=True),
            nn.Embedding(sizes[3]//self.cycle + 1, 2*rank, sparse=True),
        ])
        if model == 'TeriRot-ConvE':
            self.Teri = ConvE(emb_dim=2 * self.rank, reshape=reshape, kernel_size=kernel_size, out_channel=out_channel)
        elif model == 'TeriRot-ConvR':
            self.Teri = ConvR(emb_dim=2 * self.rank, reshape=reshape, kernel_size=kernel_size, out_channel=out_channel,
                              dev=dev)
        else:
            self.Teri = Attention(d_embd=2 * self.rank, d_kv=reshape[0])
        self.dev = dev
        if rank % 2 != 0:
            raise "rank need to be devided by 2.."

        for i in range(len(self.embeddings)):
            torch.nn.init.xavier_uniform_(self.embeddings[i].weight.data)
    @staticmethod
    def has_time():
        return False
    def forward_over_time(self, x):
        raise NotImplementedError("no.")
    def score(self, x):
        lhs = self.embeddings[0](x[:, 0])
        rel = self.embeddings[1](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])
        base_ent = self.embeddings[6](torch.div(x[:, 3], self.cycle, rounding_mode='floor'))
        base = self.embeddings[7](torch.div(x[:, 3], self.cycle, rounding_mode='floor'))
        time = self.embeddings[4](x[:, 3]) +base
        time_ent = self.embeddings[3](x[:, 3]) +base_ent
        comp_time = self.embeddings[5](x[:, 3])  
        rel_ = rel*comp_time 
        rel_ = rel + rel_
        c = self.Teri.forward(lhs, rel_)
        lhs = c * lhs
        lhs_rel_1 = self.opt(lhs, rel_) - self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_)) 
        lhs_rel_2 = -self.opt(lhs, rel_) + self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_)) 
        return torch.sum(
            lhs_rel_1*(rhs) + lhs_rel_2*(time_ent ),
            1, keepdim=True
        )
    def opt(self, emb1, emb2):
        return emb1*emb2
    def forward(self, x):
        lhs = self.embeddings[0](x[:, 0])
        rel = self.embeddings[1](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])
        base_ent = self.embeddings[6](torch.div(x[:, 3], self.cycle, rounding_mode='floor'))
        base = self.embeddings[7](torch.div(x[:, 3], self.cycle, rounding_mode='floor'))
        time = self.embeddings[4](x[:, 3]) +base
        time_ent = self.embeddings[3](x[:, 3]) +base_ent
        comp_time = self.embeddings[5](x[:, 3])  
        rel_ = rel*comp_time
        rel_ = rel + rel_
        c = self.Teri.forward(lhs, rel_)
        lhs = c * lhs
        lhs_rel_1 = self.opt(lhs, rel_) - self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_)) 
        lhs_rel_2 = -self.opt(lhs, rel_) + self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_)) 
        right = self.embeddings[0].weight
        div = 4
        lhs_de = torch.chunk(lhs, div, dim=1)
        rel_de = torch.chunk(rel, div, dim=1)
        rhs_de = torch.chunk(rhs, div, dim=1)
        l_n = 2
        lhs_r = lhs_de[0] ** l_n
        rel_r = rel_de[0] ** l_n
        rhs_r = rhs_de[0] ** l_n
        for i in range(1, div):
            lhs_r = lhs_r + lhs_de[i] ** l_n
            rhs_r = rhs_r + rhs_de[i] ** l_n
            rel_r = rel_r + rel_de[i] ** l_n
        return (
                    (lhs_rel_1@((right).transpose(0, 1))) 
                    + torch.sum(lhs_rel_2*((time_ent )), dim=1).unsqueeze(1)
               ), (
                   torch.sqrt(lhs_r),
                   torch.sqrt(rel_r),
                   torch.sqrt(rhs_r),
               ), (self.embeddings[3].weight[:-1],
               self.embeddings[4].weight[:-1],
               self.embeddings[5].weight[:-1],
               self.embeddings[6].weight[:-1],
               self.embeddings[7].weight[:-1],
               )

    def get_rhs(self, chunk_begin: int, chunk_size: int):
        return self.embeddings[0].weight.data[
               chunk_begin:chunk_begin + chunk_size
               ].transpose(0, 1)
    def complex_mul(self, emb1, emb2):
        a,b = torch.chunk(emb1, 2, dim=1)
        c,d = torch.chunk(emb2, 2, dim=1)
        return torch.cat(((a*c - b*d), (a*d + b*c)), dim=1)
    def rotate(self, emb_re, emb_im, rot_re, rot_im):
        return torch.cat((emb_re*rot_re + emb_im * rot_im, emb_im*rot_re - emb_re*rot_im), dim=-1)

    def get_queries(self, queries: torch.Tensor):

        lhs = self.embeddings[0](queries[:, 0])
        rel = self.embeddings[1](queries[:, 1])
        base_ent = self.embeddings[6](torch.div(queries[:, 3], self.cycle, rounding_mode='floor'))
        base = self.embeddings[7](torch.div(queries[:, 3], self.cycle, rounding_mode='floor'))
        time = self.embeddings[4](queries[:, 3]) +base
        time_ent = self.embeddings[3](queries[:, 3]) +base_ent
        comp_time = self.embeddings[5](queries[:, 3])  
        rel_ = rel*comp_time
        rel_ = rel + rel_
        lhs_rel_1 = self.opt(lhs, rel_) - self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_))
        lhs_rel_2 = -self.opt(lhs, rel_) + self.opt(time_ent, time)  +  (self.opt(lhs, time) + self.opt(time_ent, rel_))
        return (lhs_rel_1, lhs_rel_2), time_ent 
