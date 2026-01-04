class PolicyEngine:
    def __init__(self):
        pass

    def filter(self, master_df, history):
        """
        Filters the Question Pool based on business rules.
        1. Remove questions already answered.
        2. (Optional) Filter by specific subject if selected.
        """
        if not history:
            return master_df.copy()
            
        seen_qids = [x['qid'] for x in history]
        
        # Rule: Exclude seen questions
        pool = master_df[~master_df['qid'].isin(seen_qids)].copy()
        
        return pool